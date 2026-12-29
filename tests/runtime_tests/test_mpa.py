# Copyright 2025 Pasteur Labs. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the MPA module."""

import csv
import io
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from pydantic import ValidationError

from tesseract_core.runtime import mpa
from tesseract_core.runtime.config import update_config
from tesseract_core.runtime.experimental import (
    log_artifact,
    log_metric,
    log_parameter,
)
from tesseract_core.runtime.mpa import start_run


class Always200Handler(BaseHTTPRequestHandler):
    """HTTP request handler that always returns 200."""

    def do_GET(self):
        """Handle GET requests with 200."""
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(b"{}")

    def do_POST(self):
        """Handle POST requests with 200."""
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(b"{}")

    def log_message(self, format, *args):
        """Suppress log messages."""


@pytest.fixture(scope="module")
def dummy_mlflow_server():
    """Start a dummy HTTP server that always returns 200 (success)."""
    server = HTTPServer(("localhost", 0), Always200Handler)
    port = server.server_address[1]

    # Start server in a background thread
    server_thread = threading.Thread(target=server.serve_forever, daemon=True)
    server_thread.start()

    try:
        yield f"http://localhost:{port}"
    finally:
        # Shutdown server
        server.shutdown()


def test_start_run_context_manager():
    """Test that start_run works as a context manager."""
    with start_run():
        log_parameter("test_param", "value")
        log_metric("test_metric", 0.5)


def test_no_active_run_error():
    """Test that logging functions raise error when no run is active."""
    with pytest.raises(RuntimeError, match="No active MPA run"):
        log_parameter("test", "value")

    with pytest.raises(RuntimeError, match="No active MPA run"):
        log_metric("test", 0.5)

    with pytest.raises(RuntimeError, match="No active MPA run"):
        log_artifact("test.txt")


def test_nested_runs():
    """Test that nested runs work correctly."""
    with start_run():
        log_parameter("outer", "value1")

        with start_run():
            log_parameter("inner", "value2")
            log_metric("inner_metric", 1.0)

        # Should still work in outer context
        log_parameter("outer2", "value3")


def test_concurrent_runs_do_not_clobber_stdio(tmp_path):
    """Concurrent runs must leave stdout and stderr unchanged."""
    runners = 4
    runs_each = 25
    before = {fd: (os.fstat(fd).st_dev, os.fstat(fd).st_ino) for fd in (1, 2)}
    saved = {fd: os.dup(fd) for fd in (1, 2)}
    barrier = threading.Barrier(runners)
    failures = []

    def run_repeatedly(runner):
        try:
            barrier.wait()
            for index in range(runs_each):
                run_dir = tmp_path / f"runner-{runner}-run-{index}"
                with start_run(base_dir=str(run_dir)):
                    pass
        except BaseException as exc:  # noqa: BLE001 -- surface any thread failure below
            failures.append(exc)

    try:
        threads = [
            threading.Thread(target=run_repeatedly, args=(runner,))
            for runner in range(runners)
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=60)
            assert not thread.is_alive(), "a run never finished"

        after = {fd: (os.fstat(fd).st_dev, os.fstat(fd).st_ino) for fd in (1, 2)}
    finally:
        # An unpatched failure can poison the test process, so restore the
        # descriptors before reporting it.
        for fd, backup in saved.items():
            os.dup2(backup, fd)
            os.close(backup)

    assert not failures and after == before, (
        f"run failures: {failures!r}\n"
        f"stdio was left pointing elsewhere: {before} -> {after}"
    )


def test_output_printed_while_the_log_sink_runs_goes_to_the_log(tmp_path):
    """Output printed while the log sink runs goes to the log, but the sink's own prints don't."""
    try:
        sys.stdout.fileno()
        sys.stderr.fileno()
    except io.UnsupportedOperation:
        # redirect_stdio leaves streams without a file descriptor alone.
        pytest.skip("needs stdio with file descriptors, e.g. pytest --capture=fd")

    # Each line has a small chance of being printed while the sink runs. Without
    # per-thread routing, all of 20 local runs failed by line 74, so 200 lines
    # leave a margin.
    lines = 200
    received = []

    def sink(line):
        # Prints like a user's sink would, which must not end up in the log.
        print(f"sink got: {line}")
        received.append(line)
        (tmp_path / f"{line}.seen").touch()

    logfile = tmp_path / "tesseract.log"
    with mpa.redirect_stdio(logfile, log_sink=sink):
        for index in range(lines):
            print(f"line-{index}", file=sys.stderr, flush=True)
            # Print the next line as soon as the sink has seen this one, while
            # it may still be running. The deadline is generous so that a slow
            # machine doesn't fail the test, and the test polls often so that
            # the next print follows the sink closely.
            deadline = time.monotonic() + 10
            while not (tmp_path / f"line-{index}.seen").exists():
                assert time.monotonic() < deadline, f"the sink never got line-{index}"
                time.sleep(0.001)

    expected = [f"line-{index}" for index in range(lines)]
    assert logfile.read_text().splitlines() == expected
    assert received == expected


def test_sink_routed_stream_forwards_to_the_stream_for_the_current_thread():
    """Attribute writes, iteration and ``with`` reach the stream the thread is routed to."""
    redirected, original = io.StringIO("a\nb\n"), io.StringIO()
    sink_state = threading.local()
    stream = mpa._SinkRoutedStream(redirected, original, sink_state)

    stream.marker = "redirected"
    sink_state.active = True
    stream.marker = "original"
    sink_state.active = False
    assert (redirected.marker, original.marker) == ("redirected", "original")

    assert list(stream) == ["a\n", "b\n"]

    with stream as entered:
        assert entered is stream
    assert redirected.closed
    assert not original.closed


def test_file_backend_default():
    """Test that FileBackend is used by default."""
    backend = mpa._create_backend(None)
    assert isinstance(backend, mpa.FileBackend)


def test_file_backend_empty_mlflow_uri():
    """Test that FileBackend is used when mlflow_tracking_uri is empty."""
    update_config(mlflow_tracking_uri="")
    backend = mpa._create_backend(None)
    assert isinstance(backend, mpa.FileBackend)


def test_uses_custom_base_directory(tmpdir):
    outdir = tmpdir / "mpa_test"
    backend = mpa.FileBackend(base_dir=str(outdir))
    assert backend.log_dir == outdir / "logs"


def test_log_parameter_content():
    """Test parameter logging creates correct JSON content."""
    backend = mpa.FileBackend()
    backend.log_parameter("model_name", "test_model")
    backend.log_parameter("epochs", 10)
    backend.log_parameter("learning_rate", 0.001)

    # Verify JSON file content
    assert backend.params_file.exists()
    with open(backend.params_file) as f:
        params = json.load(f)

    assert params["model_name"] == "test_model"
    assert params["epochs"] == 10
    assert params["learning_rate"] == 0.001


def test_log_metric_content():
    """Test metric logging creates correct CSV content."""
    backend = mpa.FileBackend()
    backend.log_metric("accuracy", 0.95)
    backend.log_metric("loss", 0.05, step=1)

    # Verify CSV file content
    assert backend.metrics_file.exists()
    with open(backend.metrics_file) as f:
        reader = csv.DictReader(f)
        metrics = list(reader)

    assert len(metrics) == 2

    # First metric (auto-generated step)
    assert metrics[0]["key"] == "accuracy"
    assert float(metrics[0]["value"]) == 0.95
    assert int(metrics[0]["step"]) == 0
    assert "timestamp" in metrics[0]

    # Second metric (explicit step)
    assert metrics[1]["key"] == "loss"
    assert float(metrics[1]["value"]) == 0.05
    assert int(metrics[1]["step"]) == 1


def test_log_metric_key_outside_the_default_encoding():
    """The metrics file is UTF-8 even where that is not the platform's default."""
    key = "\N{GREEK SMALL LETTER RHO}_max"
    backend = mpa.FileBackend()
    backend.log_metric(key, 1.0)

    with open(backend.metrics_file, encoding="utf-8", newline="") as f:
        metrics = list(csv.DictReader(f))

    assert metrics[0]["key"] == key


def test_log_artifact_content(tmpdir):
    """Test artifact logging copies files correctly."""
    backend = mpa.FileBackend()

    # Create a test file with specific content
    test_file = tmpdir / "model_summary.txt"
    test_content = "Model: CNN\nAccuracy: 95.2%\nLoss: 0.048"
    test_file.write_text(test_content, encoding="utf-8")

    # Log the artifact
    backend.log_artifact(str(test_file))

    # Verify file was copied with correct content
    copied_file = backend.artifacts_dir / "model_summary.txt"
    assert copied_file.exists()
    assert copied_file.read_text() == test_content


def test_log_artifact_missing_file():
    """Test that logging non-existent artifact raises error."""
    backend = mpa.FileBackend()

    with pytest.raises(FileNotFoundError, match="Artifact file not found"):
        backend.log_artifact("non_existent_file.txt")


def test_mlflow_backend_creation(dummy_mlflow_server):
    """Test that MLflowBackend creation works when server returns 200."""
    update_config(mlflow_tracking_uri=dummy_mlflow_server)
    backend = mpa.MLflowBackend()
    assert isinstance(backend, mpa.MLflowBackend)


def test_mlflow_backend_creation_fails_with_unreachable_server():
    """Test that MLflowBackend creation fails when server is unreachable."""
    update_config(mlflow_tracking_uri="https://unreachable")
    with pytest.raises(
        RuntimeError,
        match="Failed to connect to MLflow tracking server at https://unreachable",
    ):
        mpa.MLflowBackend()


def test_mlflow_non_http_scheme_raises_error():
    """Test that non-HTTP/HTTPS schemes raise an error."""
    update_config(mlflow_tracking_uri="sqlite:///mlflow.db")
    with pytest.raises(
        ValueError,
        match="Tesseract only supports accessing MLflow server via HTTP/HTTPS",
    ):
        mpa.MLflowBackend()


@pytest.mark.parametrize("uri", ["localhost:5000", "mlflow.example.com:5000/prefix"])
def test_mlflow_host_port_uri_defaults_to_https(mocker, uri):
    """A host:port URI gets the default scheme instead of its host being taken for one."""
    update_config(mlflow_tracking_uri=uri)
    get = mocker.patch.object(mpa.requests, "get")
    mpa.MLflowBackend()
    assert get.call_args.args[0] == f"https://{uri}"


def test_mlflow_run_extra_args(mocker, dummy_mlflow_server):
    """Test passing a dict with basic tags."""
    kwargs = {"tags": {"env": "prod", "team": "ml"}}
    kwargs_str = repr(kwargs)

    # Mock the mlflow module to avoid actual MLflow calls
    mocked_start_run = mocker.patch("mlflow.start_run")

    update_config(
        mlflow_tracking_uri=dummy_mlflow_server, mlflow_run_extra_args=kwargs_str
    )

    backend = mpa.MLflowBackend()

    # Make sure kwargs are forwarded correctly to mlflow.start_run
    backend.start_run()
    mocked_start_run.assert_called_with(**kwargs)


def test_mlflow_end_run_marks_finished_on_success(
    mocker, dummy_mlflow_server, tmp_path
):
    """A normal start_run exit ends the MLflow run with status FINISHED."""
    mocked_start_run = mocker.patch("mlflow.start_run")
    mocked_end_run = mocker.patch("mlflow.end_run")

    update_config(mlflow_tracking_uri=dummy_mlflow_server)

    with start_run(base_dir=str(tmp_path)):
        pass

    mocked_start_run.assert_called_once()
    mocked_end_run.assert_called_once_with(status="FINISHED")


def test_mlflow_end_run_marks_failed_on_exception(
    mocker, dummy_mlflow_server, tmp_path
):
    """An exception inside start_run ends the MLflow run with status FAILED."""
    mocked_start_run = mocker.patch("mlflow.start_run")
    mocked_end_run = mocker.patch("mlflow.end_run")

    update_config(mlflow_tracking_uri=dummy_mlflow_server)

    with (
        pytest.raises(RuntimeError, match="solver diverged"),
        start_run(base_dir=str(tmp_path)),
    ):
        raise RuntimeError("solver diverged")

    mocked_start_run.assert_called_once()
    mocked_end_run.assert_called_once_with(status="FAILED")

    with pytest.raises(RuntimeError, match="No active MPA run"):
        log_metric("residual", 0.5)


def test_mlflow_backend_end_run_status_arg(mocker, dummy_mlflow_server):
    """MLflowBackend.end_run defaults to FINISHED and passes FAILED when failed=True."""
    mocked_end_run = mocker.patch("mlflow.end_run")

    update_config(mlflow_tracking_uri=dummy_mlflow_server)
    backend = mpa.MLflowBackend()

    backend.end_run()
    backend.end_run(failed=True)

    assert mocked_end_run.call_args_list == [
        mocker.call(status="FINISHED"),
        mocker.call(status="FAILED"),
    ]


def test_mlflow_run_extra_args_parsing():
    # This is actually a test for config.py but we add it here for now

    with pytest.raises(ValidationError):
        # Not a valid Python object
        update_config(mlflow_run_extra_args="{'unbalanced dict': True")

    with pytest.raises(ValidationError):
        # Not a dict
        update_config(mlflow_run_extra_args="['this is a list']")

    with pytest.raises(ValidationError):
        # Not str keys
        update_config(mlflow_run_extra_args="{0: 'hey there'}")

    # All good
    update_config(mlflow_run_extra_args="{'hey there': 'general kenobi'}")

    # Passing dicts directly is fine, too
    update_config(mlflow_run_extra_args={"hey there": "general kenobi"})
