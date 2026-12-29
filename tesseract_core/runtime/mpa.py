# Copyright 2025 Pasteur Labs. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Metrics, Parameters, and Artifacts (MPA) library for Tesseract Core."""

import csv
import json
import os
import shutil
import sys
import threading
from abc import ABC, abstractmethod
from collections.abc import Callable, Generator
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from datetime import datetime
from io import UnsupportedOperation
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import requests

from tesseract_core.runtime.config import get_config
from tesseract_core.runtime.logs import LogStreamer

# File descriptor redirection changes process-global state and must remain nested.
_STDIO_REDIRECT_LOCK = threading.RLock()


class BaseBackend(ABC):
    """Base class for MPA backends."""

    def __init__(self, base_dir: str | None = None) -> None:
        if base_dir is None:
            base_dir = get_config().output_path
        self.log_dir = Path(base_dir) / "logs"
        self.log_dir.mkdir(parents=True, exist_ok=True)

    @abstractmethod
    def log_parameter(self, key: str, value: Any) -> None:
        """Log a parameter."""

    @abstractmethod
    def log_metric(self, key: str, value: float, step: int | None = None) -> None:
        """Log a metric."""

    @abstractmethod
    def log_artifact(self, local_path: str) -> None:
        """Log an artifact."""

    @abstractmethod
    def start_run(self) -> None:
        """Start a new run."""

    @abstractmethod
    def end_run(self, failed: bool = False) -> None:
        """End the current run."""


class FileBackend(BaseBackend):
    """MPA backend that writes to local files."""

    def __init__(self, base_dir: str | None = None) -> None:
        super().__init__(base_dir)
        # Initialize log files
        self.params_file = self.log_dir / "parameters.json"
        self.metrics_file = self.log_dir / "metrics.csv"
        self.artifacts_dir = self.log_dir / "artifacts"
        self.artifacts_dir.mkdir(exist_ok=True)

        # Initialize parameters dict and metrics list
        self.parameters = {}
        self.metrics = []

        # Initialize CSV file with headers
        with open(self.metrics_file, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["timestamp", "key", "value", "step"])

    def log_parameter(self, key: str, value: Any) -> None:
        """Log a parameter to JSON file."""
        self.parameters[key] = value
        with open(self.params_file, "w") as f:
            json.dump(self.parameters, f, indent=2, default=str)

    def log_metric(self, key: str, value: float, step: int | None = None) -> None:
        """Log a metric to CSV file."""
        # Naive local time on purpose: this string is written to the metrics CSV,
        # and adding a UTC offset would change the file format users parse.
        timestamp = datetime.now().isoformat()
        step_value = (
            step
            if step is not None
            else len([m for m in self.metrics if m["key"] == key])
        )

        metric_entry = {
            "timestamp": timestamp,
            "key": key,
            "value": value,
            "step": step_value,
        }
        self.metrics.append(metric_entry)

        with open(self.metrics_file, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([timestamp, key, value, step_value])

    def log_artifact(self, local_path: str) -> None:
        """Copy artifact to the artifacts directory."""
        source_path = Path(local_path)
        if not source_path.exists():
            raise FileNotFoundError(f"Artifact file not found: {local_path}")

        dest_path = self.artifacts_dir / source_path.name
        shutil.copy2(source_path, dest_path)

    def start_run(self) -> None:
        """Start a new run. File backend doesn't need special start logic."""

    def end_run(self, failed: bool = False) -> None:
        """End the current run. File backend doesn't need special end logic."""


class MLflowBackend(BaseBackend):
    """MPA backend that writes to an MLflow tracking server."""

    def __init__(self, base_dir: str | None = None) -> None:
        super().__init__(base_dir)
        os.environ["GIT_PYTHON_REFRESH"] = (
            "quiet"  # Suppress potential MLflow git warnings
        )

        # Imported lazily because importing mlflow dominates runtime startup
        # time, and most Tesseracts never use it.
        import mlflow

        self._mlflow = mlflow

        config = get_config()
        tracking_uri = config.mlflow_tracking_uri

        if "://" not in tracking_uri:
            tracking_uri = f"https://{tracking_uri}"

        parsed = urlparse(tracking_uri)
        if parsed.scheme not in ("http", "https"):
            raise ValueError(
                f"Tesseract only supports accessing MLflow server via HTTP/HTTPS (got URI scheme: {parsed.scheme})"
            )

        self._ensure_mlflow_reachable(tracking_uri)
        self._mlflow.set_tracking_uri(tracking_uri)

    def _ensure_mlflow_reachable(self, mlflow_tracking_uri: str) -> None:
        """Check if the MLflow tracking server is reachable."""
        # Check for MLflow credentials in environment variables
        username = os.environ.get("MLFLOW_TRACKING_USERNAME")
        password = os.environ.get("MLFLOW_TRACKING_PASSWORD")

        if (username and not password) or (password and not username):
            raise RuntimeError(
                "If one of MLFLOW_TRACKING_USERNAME and MLFLOW_TRACKING_PASSWORD is defined, "
                "both must be defined."
            )

        auth = None
        if username and password:
            auth = (username, password)

        try:
            response = requests.get(mlflow_tracking_uri, timeout=5, auth=auth)
            response.raise_for_status()
        except requests.HTTPError as e:
            raise RuntimeError(
                f"MLflow tracking server at {mlflow_tracking_uri} returned an error response: "
                f"{e.response.status_code} {e.response.reason}. "
                "Please check that the server is configured correctly. "
                "If your MLflow server has authentication enabled, please make sure that "
                "MLFLOW_TRACKING_USERNAME and MLFLOW_TRACKING_PASSWORD are set correctly. "
                "To switch to file-based logging instead, set TESSERACT_MLFLOW_TRACKING_URI "
                "to an empty string."
            ) from e
        except requests.RequestException as e:
            raise RuntimeError(
                f"Failed to connect to MLflow tracking server at {mlflow_tracking_uri}. "
                "Please make sure an MLflow server is running at this address and "
                "TESSERACT_MLFLOW_TRACKING_URI is set correctly. "
                "To switch to file-based logging instead, set TESSERACT_MLFLOW_TRACKING_URI "
                "to an empty string."
            ) from e

    def log_parameter(self, key: str, value: Any) -> None:
        """Log a parameter to MLflow."""
        self._mlflow.log_param(key, value)

    def log_metric(self, key: str, value: float, step: int | None = None) -> None:
        """Log a metric to MLflow."""
        self._mlflow.log_metric(key, value, step=step)

    def log_artifact(self, local_path: str) -> None:
        """Log an artifact to MLflow."""
        self._mlflow.log_artifact(local_path)

    def start_run(self) -> None:
        """Start a new MLflow run with optional extra arguments from config."""
        config = get_config()
        run_extra_args = config.mlflow_run_extra_args
        self._mlflow.start_run(**run_extra_args)

    def end_run(self, failed: bool = False) -> None:
        """End the current MLflow run."""
        self._mlflow.end_run(status="FAILED" if failed else "FINISHED")


def _create_backend(base_dir: str | None) -> BaseBackend:
    """Create the appropriate backend based on environment."""
    config = get_config()
    if config.mlflow_tracking_uri:
        return MLflowBackend(base_dir)
    else:
        return FileBackend(base_dir)


# Context variable for the current backend instance
_current_backend: ContextVar[BaseBackend] = ContextVar("current_backend")


def _get_current_backend() -> BaseBackend:
    """Get the current backend instance from context variable."""
    try:
        return _current_backend.get()
    except LookupError as exc:
        raise RuntimeError(
            "No active MPA run. Use 'with mpa.start_run():' to start a run."
        ) from exc


class _SinkRoutedStream:
    """Stands in for ``sys.stdout`` or ``sys.stderr`` while a log sink is active.

    The thread running the sink gets the original stream, and every other
    thread gets the redirected one.
    """

    def __init__(
        self, redirected: Any, original: Any, sink_state: threading.local
    ) -> None:
        object.__setattr__(self, "_redirected", redirected)
        object.__setattr__(self, "_original", original)
        object.__setattr__(self, "_sink_state", sink_state)

    def _current_stream(self) -> Any:
        if getattr(self._sink_state, "active", False):
            return self._original
        return self._redirected

    def __getattr__(self, name: str) -> Any:
        return getattr(self._current_stream(), name)

    def __setattr__(self, name: str, value: Any) -> None:
        setattr(self._current_stream(), name, value)

    # Python looks up these methods on the class, bypassing __getattr__.
    def __enter__(self) -> Any:
        self._current_stream().__enter__()
        return self

    def __exit__(self, *exc_info: object) -> Any:
        return self._current_stream().__exit__(*exc_info)

    def __iter__(self) -> Any:
        return iter(self._current_stream())


@contextmanager
def redirect_stdio(
    logfile: str | Path,
    log_sink: Callable[[str], Any] | None = None,
) -> Generator[None, None, None]:
    """Context manager for redirecting stdout and stderr to a log file.

    Both stdout and stderr are redirected at the OS level (via ``dup2``) to a
    regular file.  This is safe for foreign runtimes (Julia, CUDA, MPI, …)
    that write to fd 1 / fd 2 from their own threads — regular-file writes
    never block on buffer pressure, unlike ``os.pipe()`` which can deadlock
    when the kernel buffer fills and the Python reader thread is starved by
    the GIL.

    If *log_sink* is provided, a :class:`LogStreamer` thread tails the log
    file and forwards each line to the sink in near-real-time.

    Because file descriptor redirection changes process-global state,
    concurrent uses are serialized for the entire context. Streams without
    a file descriptor are not redirected and therefore not serialized.

    Args:
        logfile: Path to the log file to write to.
        log_sink: Optional callable that receives each log line. If provided,
            logs go to the callable and the log file. If None, logs only go
            to the log file (no terminal output).
    """
    from tesseract_core.runtime.core import redirect_fd

    try:
        # Check if a file descriptor is available
        sys.stdout.fileno()
        sys.stderr.fileno()
    except UnsupportedOperation:
        # Don't redirect if stdout/stderr are not file descriptors
        # (This likely means that streams are already redirected)
        yield
        return

    with ExitStack() as stack:
        # Hold the lock through descriptor restoration and all other cleanup.
        stack.enter_context(_STDIO_REDIRECT_LOCK)
        f = stack.enter_context(open(logfile, "w"))

        # Duplicate the original stdout/stderr fds before any redirection so
        # that the log_sink can write to the real streams without recursion.
        orig_stdout_fd = os.dup(sys.stdout.fileno())
        orig_stdout_file = os.fdopen(orig_stdout_fd, "w")
        stack.callback(orig_stdout_file.close)

        orig_stderr_fd = os.dup(sys.stderr.fileno())
        orig_stderr_file = os.fdopen(orig_stderr_fd, "w")
        stack.callback(orig_stderr_file.close)

        # Redirect both stdout and stderr to the log file at the OS level.
        # Using the same underlying file description (f.fileno()) for both
        # means the kernel serialises writes — giving proper interleaving,
        # the same as shell `cmd > log 2>&1`.
        stack.enter_context(redirect_fd(sys.stdout, f.fileno()))
        stack.enter_context(redirect_fd(sys.stderr, f.fileno()))

        if log_sink is not None:
            # Wrap the user sink so it writes to the *original* stdout/stderr,
            # preventing infinite recursion when the sink itself prints. Only
            # the thread running the sink is rerouted, because the code being
            # logged keeps printing meanwhile and its output belongs in the log.
            sink_state = threading.local()

            def safe_sink(msg: str) -> None:
                sink_state.active = True
                try:
                    log_sink(msg)
                finally:
                    sink_state.active = False

            old_stdout, old_stderr = sys.stdout, sys.stderr
            sys.stdout = _SinkRoutedStream(old_stdout, orig_stdout_file, sink_state)
            sys.stderr = _SinkRoutedStream(old_stderr, orig_stderr_file, sink_state)
            stack.callback(setattr, sys, "stderr", old_stderr)
            stack.callback(setattr, sys, "stdout", old_stdout)

            streamer = LogStreamer(logfile, safe_sink)
            streamer.start()
            # Register in this order so LIFO cleanup does:
            #   1. flush Python buffers → data lands in logfile
            #   2. stop streamer → drains remaining logfile content
            stack.callback(streamer.stop)
            stack.callback(sys.stderr.flush)
            stack.callback(sys.stdout.flush)

        yield


@contextmanager
def start_run(
    base_dir: str | None = None,
    log_sink: Callable[[str], Any] | None = None,
) -> Generator[None, None, None]:
    """Context manager for starting and ending a run.

    Args:
        base_dir: Base directory for the run. If None, uses current directory.
        log_sink: Optional callable that receives each log line. If provided,
            logs go to the callable and the log file. If None, logs only go
            to the log file (no terminal output).
    """
    backend = _create_backend(base_dir)
    token = _current_backend.set(backend)
    backend.start_run()

    logfile = backend.log_dir / "tesseract.log"

    failed = False
    try:
        with redirect_stdio(logfile, log_sink=log_sink):
            yield
    except BaseException:
        failed = True
        raise
    finally:
        try:
            backend.end_run(failed=failed)
        finally:
            _current_backend.reset(token)
