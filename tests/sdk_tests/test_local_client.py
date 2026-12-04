# Copyright 2025 Pasteur Labs. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for serving Tesseracts in dedicated subprocesses.

These spawn real ``tesseract-runtime serve`` processes (but no containers), so
they exercise the actual startup / health-check / removal path.
"""

import logging
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import textwrap
import time
from pathlib import Path

import numpy as np
import pytest
import requests

from tesseract_core import Tesseract
from tesseract_core.sdk import local_client, serving, venv_provision
from tesseract_core.sdk.api_parse import TesseractBuildConfig
from tesseract_core.sdk.exceptions import UserError
from tesseract_core.sdk.tesseract import RequestedEncoding
from tesseract_core.sdk.venv_provision import DEFAULT_PYTHON

pytestmark = pytest.mark.timeout(120)


def _has_cuda_device() -> bool:
    """Whether this machine exposes a CUDA device, as a spawned server sees it."""
    from tesseract_core.runtime.cuda import api as cuda_api

    return cuda_api.has_device()


def _process_alive(pid: int) -> bool:
    """Whether `pid` still exists, without reaping or signalling it."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def test_serve_and_remove(dummy_api_path):
    served = local_client.serve(dummy_api_path, python_executable=sys.executable)
    try:
        assert local_client.is_running(served)
        assert served.port != 0
    finally:
        logs = served.logs().decode()
        served.remove(force=True)

    assert not local_client.is_running(served)
    assert not served.log_path.exists()
    # uvicorn announces itself on startup; if we captured nothing, log capture
    # is broken even though the health check passed.
    assert logs.strip()


def test_wait_reports_the_exit_code(dummy_api_path):
    """`wait` answers with a StatusCode dict, as a container's does."""
    served = local_client.serve(dummy_api_path, python_executable=sys.executable)
    served.remove(force=True)

    assert served.wait(timeout=5)["StatusCode"] is not None


def test_wait_times_out_on_a_running_process(dummy_api_path):
    """Waiting on a live Tesseract gives up rather than blocking for its lifetime."""
    served = local_client.serve(dummy_api_path, python_executable=sys.executable)
    try:
        with pytest.raises(TimeoutError, match="still running"):
            served.wait(timeout=0.2)
    finally:
        served.remove(force=True)


@pytest.mark.skipif(os.name == "nt", reason="POSIX signals")
def test_orphaned_tesseract_shuts_itself_down(dummy_api_path, tmp_path):
    """A Tesseract must not outlive the process that served it.

    `remove` covers an orderly exit, but nothing runs when the parent is killed
    outright -- and a served subprocess is otherwise invisible and immortal,
    unlike a container, which at least still shows up in `docker ps -a`.

    Signalling it is not an alternative: SIGKILL leaves the parent no chance to
    send anything, and a terminal's SIGINT goes to the foreground process group,
    which the Tesseract is deliberately not in. Hence the watch pipe in
    `tesseract_core.runtime.cli._exit_when_parent_closes`; stubbing
    `parent_watch_pipe` out fails this test.
    """
    helper = tmp_path / "helper.py"
    helper.write_text(
        textwrap.dedent(f"""
        import sys
        import time
        from tesseract_core.sdk import local_client

        served = local_client.serve({str(dummy_api_path)!r}, python_executable=sys.executable)
        print(served.process.pid, flush=True)
        time.sleep(600)
        """)
    )
    with subprocess.Popen(
        [sys.executable, str(helper)], stdout=subprocess.PIPE, text=True
    ) as parent:
        try:
            tesseract_pid = int(parent.stdout.readline().strip())
            assert _process_alive(tesseract_pid)

            parent.kill()  # no cleanup runs, so only the Tesseract can react
            parent.wait(timeout=10)

            deadline = time.monotonic() + 15
            while _process_alive(tesseract_pid) and time.monotonic() < deadline:
                time.sleep(0.2)
            assert not _process_alive(tesseract_pid), (
                "Tesseract outlived the process that served it"
            )
        finally:
            parent.kill()
            # If the mechanism under test is broken, the Tesseract is orphaned --
            # do not leave behind the very thing this is here to prevent.
            if _process_alive(tesseract_pid):
                os.kill(tesseract_pid, signal.SIGKILL)


def test_remove_refuses_a_running_process(dummy_api_path):
    """Unforced removal refuses a live Tesseract, as removing a container does."""
    served = local_client.serve(dummy_api_path, python_executable=sys.executable)
    try:
        with pytest.raises(RuntimeError, match="still running"):
            served.remove()
        assert local_client.is_running(served)
    finally:
        served.remove(force=True)


def test_remove_is_idempotent(dummy_api_path):
    served = local_client.serve(dummy_api_path, python_executable=sys.executable)
    served.remove(force=True)
    # Must not raise, even though the process and its log file are gone
    served.remove(force=True)
    # The logs really are gone, as they are for a removed container.
    with pytest.raises(FileNotFoundError):
        served.logs()


def test_a_log_that_cannot_be_deleted_is_left_at_once(tmp_path):
    """Only a file still held open is waited for; any other failure is final.

    A directory stands in for a log that cannot be deleted, since unlinking one
    fails on every platform.
    """
    started = time.monotonic()
    local_client._unlink_once_released(tmp_path)

    assert tmp_path.exists()
    assert time.monotonic() - started < local_client._LOG_RELEASE_TIMEOUT


# Nothing listens on port 1, so the health poll fails at once rather than
# racing a Tesseract that may already have come up. These tests are about
# what happens after the poll gives up, not about the poll.
_DEAD_URL = "http://127.0.0.1:1"


@pytest.mark.skipif(
    os.name == "nt",
    reason="Windows will not unlink a file the live child still holds open",
)
def test_unreadable_logs_do_not_mask_a_subprocess_startup_failure(dummy_api_path):
    """A local Tesseract fails in its own vocabulary, not Docker's.

    The startup path used to catch only `APIError`, so the `FileNotFoundError`
    a vanished log file raises escaped and replaced the failure it was being
    read to explain.

    POSIX only, because the premise needs a log file deleted from under a
    running process, which Windows refuses -- see `TesseractProcess.remove`.
    `test_any_unreadable_log_does_not_mask_the_startup_failure` makes the same
    point everywhere, without needing the file to actually go away.
    """
    served = local_client.serve(
        dummy_api_path, python_executable=sys.executable, skip_health_check=True
    )
    try:
        # Really stopped, rather than pretended so by patching `is_running`:
        # otherwise the startup path asks a live process for its exit code and
        # waits the full health timeout to be told it has none.
        served.process.terminate()
        served.process.wait(timeout=30)
        served.log_path.unlink()

        with pytest.raises((RuntimeError, TimeoutError)) as excinfo:
            serving.wait_for_health_or_dispose(served, _DEAD_URL, timeout=0.05)
        assert "stopped running during startup" in str(excinfo.value)
    finally:
        served.remove(force=True)


def test_any_unreadable_log_does_not_mask_the_startup_failure(dummy_api_path):
    """Whatever reading the logs raises, the startup failure is what surfaces.

    The point of catching broadly rather than naming a transport's exceptions:
    reading the logs is how the failure gets reported, so it must not become the
    failure. Runs on every platform, unlike the vanished-file case above.
    """
    served = local_client.serve(
        dummy_api_path, python_executable=sys.executable, skip_health_check=True
    )
    try:
        served.process.terminate()
        served.process.wait(timeout=30)

        def unreadable():
            raise RuntimeError("log storage is on fire")

        served.logs = unreadable
        with pytest.raises((RuntimeError, TimeoutError)) as excinfo:
            serving.wait_for_health_or_dispose(served, _DEAD_URL, timeout=0.05)
        assert "stopped running during startup" in str(excinfo.value)
        assert "on fire" not in str(excinfo.value)
    finally:
        del served.logs
        served.remove(force=True)


@pytest.mark.parametrize(
    "kwargs,expected",
    [
        ({}, "none"),
        ({"gpu_transport": "cuda_ipc"}, "cuda_ipc"),
        ({"runtime_config": {"gpu_transport": "cuda_ipc"}}, "cuda_ipc"),
        ({"gpu_transport": ["cuda_ipc"]}, "cuda_ipc"),
        # An explicit value wins, including when it is the default.
        (
            {"gpu_transport": "none", "runtime_config": {"gpu_transport": "cuda_ipc"}},
            "none",
        ),
    ],
)
def test_gpu_transport_reaches_child_and_client_alike(
    dummy_api_path, monkeypatch, kwargs, expected
):
    """Both ends have to agree, or inputs and outputs cross differently.

    The child reads it from its environment and the client from the spawn
    config, by two separate paths, so this pins that they resolve to the same
    thing under each way of setting it. Does not exercise the transport itself,
    which needs a GPU.

    No child is started: one configured with cuda_ipc refuses to start without
    a device, and both values are fixed before it would run anyway.
    """

    class _NotStarted:
        url = _DEAD_URL

        def logs(self):
            return b""

        def remove(self, force=False):
            pass

    monkeypatch.setattr(local_client, "serve", lambda **kwargs: _NotStarted())
    with Tesseract.from_source(
        dummy_api_path, python_executable=sys.executable, **kwargs
    ) as tess:
        runtime_config = tess._spawn_config["runtime_config"]
        child = serving.runtime_config_to_env(runtime_config).get(
            "TESSERACT_GPU_TRANSPORT"
        )
        client = tess.current_encoding.gpu_transport

    assert child == expected
    # A client that does not ask gets the server's default of "none"
    assert (client or "none") == expected


@pytest.mark.parametrize(
    ("gpu_transport", "expected"),
    [
        ("none", ("none",)),
        # A server configured with cuda_ipc only comes up where it can be used
        # (the runtime validates the config at startup), so ask for a device.
        pytest.param(
            "cuda_ipc",
            ("none", "cuda_ipc"),
            marks=pytest.mark.skipif(
                not _has_cuda_device(), reason="needs a CUDA device"
            ),
        ),
    ],
)
def test_server_capabilities_reflect_the_server(
    dummy_api_path, gpu_transport, expected
):
    """A client that did not configure the server still sees what it accepts.

    Only reads what the server advertises, since exercising the transport needs a GPU.
    """
    with Tesseract.from_source(dummy_api_path, gpu_transport=gpu_transport) as tess:
        remote = Tesseract.from_url(tess._client.url)
        for client in (tess, remote):
            capabilities = client.server_capabilities
            assert capabilities.gpu_transports == expected
            assert capabilities.output_formats == ("json", "json+base64", "json+binref")
            assert capabilities.compressions == ("none", "lz4")


def test_no_gpu_transport_without_one_on_the_server(dummy_api_path):
    """Without a GPU transport on the server, there is nothing to check or use."""
    with Tesseract.from_source(
        dummy_api_path, python_executable=sys.executable
    ) as tess:
        assert tess.resolve_gpu_transport() == "none"
        remote = Tesseract.from_url(tess._client.url)
        assert remote.resolve_gpu_transport() == "none"
        # A plain from_url client leaves everything to the server
        assert remote.current_encoding == RequestedEncoding()


def test_with_encoding_applies_to_the_view_only(
    dummy_api_path, sample_inputs, tmp_path
):
    """The response format is observable through the files json+binref leaves behind."""
    with Tesseract.from_source(dummy_api_path, output_path=tmp_path) as tess:
        tess.apply(sample_inputs)
        assert list(tmp_path.rglob("*.bin")) == []

        binref = tess.with_encoding(output_format="json+binref")
        assert binref.current_encoding.output_format == "json+binref"
        assert tess.current_encoding.output_format == "json+base64"
        result = binref.apply(sample_inputs)
        np.testing.assert_allclose(result["result"], [5.0, 8.0])
        num_files = len(list(tmp_path.rglob("*.bin")))
        assert num_files > 0

        tess.apply(sample_inputs)
        assert len(list(tmp_path.rglob("*.bin"))) == num_files

        # Every parameter the server advertises can be requested explicitly
        explicit = tess.with_encoding(gpu_transport="none", compression="lz4")
        result = explicit.apply(sample_inputs)
        np.testing.assert_allclose(result["result"], [5.0, 8.0])

        with pytest.raises(ValueError, match="does not accept gpu_transport"):
            tess.with_encoding(gpu_transport="cuda_ipc")


def test_gpu_transport_rejects_an_unknown_value(dummy_api_path):
    with pytest.raises(ValueError, match="Unknown gpu_transport"):
        Tesseract.from_source(
            dummy_api_path, python_executable=sys.executable, gpu_transport="nonsense"
        )


def test_serve_rejects_binref_without_an_output_path(dummy_api_path):
    """The same error as the containerized path, and the same type.

    A caller that moves between the two engines should not have to catch two
    different exceptions for one mistake.
    """
    with pytest.raises(UserError, match=r"json\+binref"):
        local_client.serve(
            dummy_api_path,
            python_executable=sys.executable,
            output_format="json+binref",
        )


def test_serve_rejects_missing_api():
    with pytest.raises(FileNotFoundError, match="is not a file"):
        local_client.serve("/nonexistent/tesseract_api.py")


def test_a_tesseract_on_every_interface_is_reached_on_loopback(tmp_path):
    served = local_client.TesseractProcess(
        process=None,
        host_ip="0.0.0.0",
        port=8000,
        log_path=tmp_path / "log",
        python_executable=sys.executable,
        api_path=tmp_path / "tesseract_api.py",
    )
    assert served.url == "http://127.0.0.1:8000"


def test_serve_on_explicit_port(dummy_api_path):
    from tesseract_core.sdk.engine import get_free_port

    port = get_free_port()
    served = local_client.serve(
        dummy_api_path, python_executable=sys.executable, port=port
    )
    try:
        assert served.port == port
        assert served.url.endswith(f":{port}")
    finally:
        served.remove(force=True)


def test_endpoints_over_subprocess(dummy_api_path, sample_inputs):
    with Tesseract.from_source(
        dummy_api_path, python_executable=sys.executable
    ) as tess:
        result = tess.apply(sample_inputs)
        np.testing.assert_allclose(result["result"], [5.0, 8.0])

        assert tess.health()["status"] == "ok"

        # debug mode is on by default, mirroring the in-process path, so the
        # test endpoint must be available
        assert "test" in tess.available_endpoints


def test_config_metadata_reaches_the_schema(dummy_api_path):
    """As in an image, the config's name, version and description describe the Tesseract."""
    with Tesseract.from_source(
        dummy_api_path, python_executable=sys.executable
    ) as tess:
        info = tess.openapi_schema["info"]

    assert info["title"] == "unit_vectoradd"
    assert info["version"] == "1.2.3"
    assert info["description"].strip() == "Simple tesseract that adds two vectors."


def test_runs_in_a_different_process(dummy_tesseract_package, sample_inputs):
    """The whole point: the Tesseract must not share our interpreter."""
    api_path = dummy_tesseract_package / "tesseract_api.py"
    api_path.write_text(
        api_path.read_text()
        + textwrap.dedent(
            """

            def _pid_check(inputs):
                import os
                return os.getpid()
            """
        )
    )

    tess = Tesseract.from_source(api_path)
    with tess:
        process = tess._serve_context.process
        assert process.pid != os.getpid()
        assert process.poll() is None

    assert process.poll() is not None


def test_remove_stops_the_process(dummy_api_path):
    tess = Tesseract.from_source(dummy_api_path, python_executable=sys.executable)
    tess.serve()
    served = tess._serve_context
    assert local_client.is_running(served)

    tess.teardown()

    assert not local_client.is_running(served)
    assert tess._client is None
    assert tess._serve_context is None


def test_logs_are_captured(dummy_api_path):
    tess = Tesseract.from_source(dummy_api_path, python_executable=sys.executable)
    with tess:
        assert "Uvicorn running" in tess.server_logs()

    # Logs remain available after removal
    assert "Uvicorn running" in tess.server_logs()


def test_a_tesseract_can_print_what_the_default_encoding_cannot(tmp_path):
    """Output is written as UTF-8, which is how it is read back.

    In the platform's default encoding this `print` raises on Windows, and
    fails the request it runs in.
    """
    api_path = _scratch_tesseract(
        tmp_path,
        textwrap.dedent(
            """
            from pydantic import BaseModel

            class InputSchema(BaseModel):
                name: str

            class OutputSchema(BaseModel):
                name: str

            def apply(inputs: InputSchema) -> OutputSchema:
                print("density \\N{GREEK SMALL LETTER RHO}")
                return OutputSchema(name=inputs.name)
            """
        ),
    )
    lines = []

    with Tesseract.from_source(
        api_path, python_executable=sys.executable, stream_logs=lines.append
    ) as tess:
        tess.apply({"name": "x"})

    assert "density \N{GREEK SMALL LETTER RHO}" in lines


def test_stream_logs_without_output_path(dummy_api_path, sample_inputs):
    """Streaming must work without the caller specifying an output directory."""
    lines = []

    with Tesseract.from_source(
        dummy_api_path, python_executable=sys.executable, stream_logs=lines.append
    ) as tess:
        tess.apply(sample_inputs)

    # The dummy Tesseract logs nothing itself, so assert on the mechanism having
    # run rather than on content: a missing output path would have raised.
    assert isinstance(lines, list)


def _debug_address(served):
    """Read the debug address a served Tesseract reported binding."""
    match = re.search(r"Debugger listening on ([\d.]+):(\d+)", served.logs().decode())
    return (match.group(1), int(match.group(2))) if match else None


def test_reported_debug_address_honours_an_inherited_runtime_override(
    dummy_api_path, monkeypatch, caplog
):
    """The address we log must be the one the runtime actually binds.

    We never write DEBUGPY_HOST ourselves, so an inherited
    TESSERACT_RUNTIME_DEBUGPY_HOST is what typer hands the runtime -- and it
    outranks the TESSERACT_ spelling. Reading only the latter would send the
    user's debugger to the default while the Tesseract listened elsewhere.
    """
    monkeypatch.setenv("TESSERACT_RUNTIME_DEBUGPY_HOST", "0.0.0.0")
    caplog.set_level(logging.INFO, logger="tesseract")

    served = local_client.serve(
        dummy_api_path, python_executable=sys.executable, runtime_config={"debug": True}
    )
    try:
        bound_host, _ = _debug_address(served)
        assert bound_host == "0.0.0.0", "override did not reach the runtime"

        reported = re.search(r"Attach a debugger to ([\d.]+):(\d+)", caplog.text)
        assert reported is not None, f"no attach address logged: {caplog.text}"
        assert reported.group(1) == bound_host
    finally:
        served.remove(force=True)


def test_debugger_listens_on_loopback_by_default(dummy_api_path):
    """Debugging is the point of a non-containerized Tesseract, so it's on...

    ...but on loopback: unlike a container, there is no network namespace here,
    and debugpy is unauthenticated code execution.
    """
    served = local_client.serve(
        dummy_api_path, python_executable=sys.executable, runtime_config={"debug": True}
    )
    try:
        host, port = _debug_address(served)
        assert host == "127.0.0.1"
        assert port != served.port, "Debugger must not share the API port"
    finally:
        served.remove(force=True)


def test_two_tesseracts_get_distinct_debugpy_ports(dummy_api_path):
    """The whole reason the address is configurable: both must be debuggable."""
    first = local_client.serve(
        dummy_api_path, python_executable=sys.executable, runtime_config={"debug": True}
    )
    second = local_client.serve(
        dummy_api_path, python_executable=sys.executable, runtime_config={"debug": True}
    )
    try:
        assert _debug_address(first) != _debug_address(second)
    finally:
        first.remove(force=True)
        second.remove(force=True)


def test_debugpy_port_collision_recovers_even_with_a_pinned_api_port(
    dummy_api_path, monkeypatch
):
    """A collision on a port we chose must be retried, not surfaced.

    The API port can be pinned by the caller while the debug port is still
    picked automatically. Deciding retriability from the API port alone would
    refuse to recover from a collision of our own making.
    """
    import socket
    from contextlib import closing

    from tesseract_core.sdk.engine import get_free_port

    api_port = get_free_port()
    taken = get_free_port(exclude=(api_port,))
    calls = []

    def fake_get_free_port(within_range=None, exclude=()):
        # Hand out an already-bound port first, a usable one afterwards.
        calls.append(1)
        return taken if len(calls) == 1 else get_free_port(exclude=(api_port, taken))

    monkeypatch.setattr(local_client, "get_free_port", fake_get_free_port)

    with closing(socket.socket()) as occupied:
        occupied.bind(("127.0.0.1", taken))
        occupied.listen(1)

        served = local_client.serve(
            dummy_api_path,
            port=api_port,
            runtime_config={"debug": True},
            python_executable=sys.executable,
        )
        try:
            assert local_client.is_running(served)
            _, port = _debug_address(served)
            assert port != taken, "retried onto the port that was already in use"
            assert served.port == api_port, "pinned API port must be honoured"
        finally:
            served.remove(force=True)


def test_inherited_runtime_override_cannot_hijack_the_debugpy_port(
    dummy_api_path, monkeypatch
):
    """An exported setting must not override the port we picked per Tesseract.

    The child inherits our environment, so a TESSERACT_RUNTIME_DEBUGPY_PORT the
    caller exported is already there -- and typer resolves it as a CLI option,
    which beats the TESSERACT_DEBUGPY_PORT we set. Every Tesseract would land on
    the same port and the second would fail to start.
    """
    monkeypatch.setenv("TESSERACT_RUNTIME_DEBUGPY_PORT", "47777")

    with (
        Tesseract.from_source(
            dummy_api_path, python_executable=sys.executable
        ) as first,
        Tesseract.from_source(
            dummy_api_path, python_executable=sys.executable
        ) as second,
    ):
        ports = {_debug_address(t._serve_context)[1] for t in (first, second)}

    assert len(ports) == 2, "both Tesseracts used the inherited port"
    assert 47777 not in ports


def test_debugger_can_be_opted_out(dummy_api_path):
    """Turning off debug mode must also mean no debugger.

    Debug mode is what starts a debugger, here as everywhere else, so there is
    no separate knob to disable one -- which is what someone running dedicated
    processes for isolation rather than debugging wants anyway, since debug mode
    also exposes tracebacks and the `test` endpoint.
    """
    served = local_client.serve(
        dummy_api_path,
        python_executable=sys.executable,
        runtime_config={"debug": False},
    )
    try:
        assert _debug_address(served) is None
    finally:
        logs = served.logs().decode()
        served.remove(force=True)

    assert "Debugger listening" not in logs


def test_two_tesseracts_get_distinct_ports(dummy_api_path, sample_inputs):
    with (
        Tesseract.from_source(
            dummy_api_path, python_executable=sys.executable
        ) as first,
        Tesseract.from_source(
            dummy_api_path, python_executable=sys.executable
        ) as second,
    ):
        assert first._client.url != second._client.url
        np.testing.assert_allclose(first.apply(sample_inputs)["result"], [5.0, 8.0])
        np.testing.assert_allclose(second.apply(sample_inputs)["result"], [5.0, 8.0])


def test_runtime_config_does_not_leak_into_parent(dummy_api_path):
    """Config goes to the child as env vars, not into our own runtime config."""
    from tesseract_core.runtime.config import get_config

    before = get_config().output_format

    with Tesseract.from_source(
        dummy_api_path, python_executable=sys.executable, output_format="json"
    ):
        assert get_config().output_format == before


def test_requires_context_manager(dummy_api_path, sample_inputs):
    tess = Tesseract.from_source(dummy_api_path, python_executable=sys.executable)
    with pytest.raises(RuntimeError, match="from_source"):
        tess.apply(sample_inputs)


def test_binref_works_without_being_given_directories(dummy_api_path, sample_inputs):
    """Binref needs scratch dirs; not being told about them is not the user's problem."""
    with Tesseract.from_source(
        dummy_api_path, python_executable=sys.executable, output_format="json+binref"
    ) as tess:
        result = tess.apply(sample_inputs)

    assert result["result"].shape == sample_inputs["a"].shape


def test_binref_pool_is_available_without_a_linux_host(dummy_api_path, sample_inputs):
    """The pool is barred for containers off Linux, not for a plain subprocess.

    A container elsewhere runs in a VM, so bind mounts cross the VM boundary and
    client and server never share a page cache. Two processes on one host do.
    """
    if os.name != "posix":
        pytest.skip("the pool decodes with a read-only mmap, which needs POSIX")

    tess = Tesseract.from_source(
        dummy_api_path,
        output_format="json+binref",
        experimental_binref_pool=True,
        python_executable=sys.executable,
    )
    with tess:
        assert tess._client._binref_pool is not None
        result = tess.apply(sample_inputs)

    assert result["result"].shape == sample_inputs["a"].shape


def _scratch_tesseract(directory: Path, api: str) -> Path:
    """Write the smallest Tesseract that can be served, and return its api file."""
    (directory / "tesseract_config.yaml").write_text('name: "scratch"\n')
    api_path = directory / "tesseract_api.py"
    api_path.write_text(api)
    return api_path


def test_startup_failure_surfaces_child_traceback(tmp_path):
    api_path = _scratch_tesseract(
        tmp_path, "raise RuntimeError('kaboom at import time')\n"
    )

    tess = Tesseract.from_source(api_path)
    with pytest.raises(RuntimeError) as excinfo:
        tess.serve()

    message = str(excinfo.value)
    assert "stopped running during startup (exit code 1)" in message
    assert "kaboom at import time" in message


def test_failed_startup_leaves_no_log_file(tmp_path):
    """The captured output is read into the error, so its file has served its purpose."""
    api_path = _scratch_tesseract(
        tmp_path, "raise RuntimeError('kaboom at import time')\n"
    )

    temp_dir = Path(tempfile.gettempdir())
    before = set(temp_dir.glob("tesseract_serve_*.log"))

    with pytest.raises(RuntimeError):
        local_client.serve(api_path)

    assert not set(temp_dir.glob("tesseract_serve_*.log")) - before


def test_startup_timeout_is_reported(dummy_api_path, monkeypatch):
    """A Tesseract that never becomes healthy reports a timeout, not a crash."""

    def never_healthy(*args, **kwargs):
        raise requests.exceptions.ConnectionError("nope")

    monkeypatch.setattr(requests, "get", never_healthy)

    with pytest.raises(TimeoutError, match="did not respond to a health check"):
        local_client.serve(
            dummy_api_path, python_executable=sys.executable, startup_timeout=1.0
        )


def test_interrupted_startup_leaves_nothing_behind(dummy_api_path, monkeypatch):
    """Ctrl+C before it is healthy must not leave a Tesseract starting unattended."""
    started = []

    def interrupted(served, *args, **kwargs):
        started.append(served)
        raise KeyboardInterrupt

    monkeypatch.setattr(local_client, "wait_for_health_or_dispose", interrupted)

    with pytest.raises(KeyboardInterrupt):
        local_client.serve(dummy_api_path, python_executable=sys.executable)

    (served,) = started
    try:
        assert not local_client.is_running(served)
        assert not served.log_path.exists()
    finally:
        served.remove(force=True)


def test_a_venv_on_our_base_python_is_a_different_interpreter(tmp_path):
    """Venv interpreters are symlinks to a shared base; the link location counts."""
    link = tmp_path / "bin" / "python"
    link.parent.mkdir()
    link.symlink_to(os.path.realpath(sys.executable))

    assert local_client._is_foreign_interpreter(str(link))
    assert not local_client._is_foreign_interpreter(sys.executable)


def test_skip_health_check_returns_immediately(dummy_api_path):
    served = local_client.serve(
        dummy_api_path, python_executable=sys.executable, skip_health_check=True
    )
    try:
        assert local_client.is_running(served)
    finally:
        served.remove(force=True)


def test_foreign_interpreter_does_not_inherit_our_import_paths(monkeypatch):
    """Our sys.path must not follow a Tesseract into a different environment."""
    monkeypatch.setenv("PYTHONPATH", "/some/other/site-packages")
    monkeypatch.setenv("VIRTUAL_ENV", "/some/other/env")

    same = local_client._runtime_env(
        Path("tesseract_api.py"),
        input_path=None,
        output_path=None,
        output_format=None,
        runtime_config=None,
        environment=None,
        foreign_interpreter=False,
    )
    assert same["PYTHONPATH"] == "/some/other/site-packages"

    foreign = local_client._runtime_env(
        Path("tesseract_api.py"),
        input_path=None,
        output_path=None,
        output_format=None,
        runtime_config=None,
        environment=None,
        foreign_interpreter=True,
    )
    assert "PYTHONPATH" not in foreign
    assert "VIRTUAL_ENV" not in foreign

    # ...unless the caller insists
    explicit = local_client._runtime_env(
        Path("tesseract_api.py"),
        input_path=None,
        output_path=None,
        output_format=None,
        runtime_config=None,
        environment={"PYTHONPATH": "/deliberate"},
        foreign_interpreter=True,
    )
    assert explicit["PYTHONPATH"] == "/deliberate"


def test_missing_interpreter_is_reported(dummy_api_path):
    with pytest.raises(FileNotFoundError, match="does not exist"):
        local_client.serve(dummy_api_path, python_executable="/nonexistent/bin/python")


@pytest.fixture
def sample_inputs():
    return {
        "a": np.array([1.0, 2.0], dtype=np.float32),
        "b": np.array([3.0, 4.0], dtype=np.float32),
        "s": 2,
    }


@pytest.mark.skipif(os.name == "nt", reason="POSIX process groups")
def test_removing_a_tesseract_does_not_kill_the_caller(dummy_api_path, tmp_path):
    """What the child's own process group is actually for.

    `remove` signals the process *group* so that uvicorn's workers go down with
    the process that spawned them. A child sharing our group puts that signal on
    us too, so disposing of a Tesseract would kill whoever created it.

    Fatal to whoever runs it, so it runs in a helper: with `popen_kwargs`
    stubbed out the helper is killed by SIGTERM at `remove`, and never reaches
    its final print. The helper is started in its own session so that the signal
    cannot reach this test runner either way.
    """
    helper = tmp_path / "helper.py"
    helper.write_text(
        textwrap.dedent(f"""
        import sys
        from tesseract_core.sdk import local_client

        if "--no-group" in sys.argv:
            local_client.popen_kwargs = lambda: {{}}

        served = local_client.serve({str(dummy_api_path)!r}, python_executable=sys.executable)
        served.remove(force=True)
        print("caller survived", flush=True)
        """)
    )

    def run(*args):
        return subprocess.run(
            [sys.executable, str(helper), *args],
            capture_output=True,
            text=True,
            start_new_session=True,
            timeout=120,
            check=False,
        )

    as_shipped = run()
    assert as_shipped.returncode == 0, as_shipped.stderr
    assert "caller survived" in as_shipped.stdout

    without_group = run("--no-group")
    assert without_group.returncode == -signal.SIGTERM, (
        "removing a Tesseract in the caller's own process group should have "
        f"killed the caller, but it exited {without_group.returncode}"
    )
    assert "caller survived" not in without_group.stdout


@pytest.mark.skipif(os.name == "nt", reason="POSIX process groups")
def test_child_runs_in_its_own_process_group(dummy_api_path):
    """The mechanism `remove` relies on to reach uvicorn's workers.

    `test_removing_a_tesseract_does_not_kill_the_caller` covers why it matters;
    this pins the mechanism itself, so a regression says which part broke.
    """
    served = local_client.serve(dummy_api_path, python_executable=sys.executable)
    try:
        assert os.getpgid(served.process.pid) != os.getpgid(os.getpid())
    finally:
        served.remove(force=True)


@pytest.mark.skipif(os.name == "nt", reason="POSIX signals")
def test_remove_escalates_to_sigkill(dummy_api_path):
    """A Tesseract that ignores SIGTERM still gets cleaned up."""
    served = local_client.serve(dummy_api_path, python_executable=sys.executable)

    # Make the child ignore SIGTERM by shortening our patience instead of
    # modifying the child: escalation must happen either way.
    monkeypatched_timeout = 0.5
    original = local_client._TERMINATE_TIMEOUT
    local_client._TERMINATE_TIMEOUT = monkeypatched_timeout
    try:
        os.killpg(os.getpgid(served.process.pid), signal.SIGSTOP)  # ignores SIGTERM
        served.remove(force=True)
    finally:
        local_client._TERMINATE_TIMEOUT = original

    assert served.process.poll() is not None


# Real Tesseracts from examples/, chosen because each breaks a different
# assumption that dummy_api_path never exercises. Deliberately not the whole
# corpus, which `test_examples.py` covers.


EXAMPLES = Path(__file__).parents[2] / "examples"


@pytest.fixture
def example_copy(tmp_path):
    """Copy an example out of the repo, so provisioning cannot pollute it.

    Resolving an environment writes a `.venv` beside the `tesseract_api.py`. A
    test that let that land in `examples/` would leave ~200 MB behind and make
    every later test in the session see a pre-built environment.
    """

    def copy(name: str) -> Path:
        destination = tmp_path / name
        # Never copy an environment: one built in a developer's checkout holds
        # absolute paths back into it, so the copy looks usable and is not.
        shutil.copytree(
            EXAMPLES / name,
            destination,
            ignore=shutil.ignore_patterns(
                ".venv", "venv", ".tesseract-venv", "__pycache__"
            ),
        )
        return destination / "tesseract_api.py"

    return copy


def _environment_dir(api_path: Path) -> Path:
    """Where the environment for the Tesseract's current requirements lives."""
    stamp = venv_provision._expected_stamp(
        *venv_provision._declared_requirements(api_path)
    )
    return venv_provision._environment_dir(
        api_path.parent / venv_provision._MANAGED_VENV_NAME, stamp
    )


def _fake_build(dest, build_config, requirements_file):
    """Stands in for `_build_pip_venv`: an interpreter file and nothing else."""
    python = venv_provision._python_in(dest)
    python.parent.mkdir(parents=True)
    python.touch()
    return python


def test_an_environment_is_built_even_when_this_one_would_do(
    example_copy, dummy_tesseract_package
):
    """Provisioning never quietly falls back to the interpreter we are running.

    `helloworld` declares nothing, and the dummy Tesseract here declares only
    something this environment already has, so both could be served from here.
    Doing that would make behaviour depend on what is installed alongside the
    SDK: an upgrade elsewhere turns an instant constructor into a slow one, no
    environment appears where the user expected one, and a Tesseract can import
    packages it never declared. `python_executable=sys.executable` asks for
    this interpreter explicitly.

    `packaging` rather than something heavier because the point is the decision,
    not the download.
    """
    declares_nothing = example_copy("helloworld")
    declares_what_we_have = dummy_tesseract_package / "tesseract_api.py"
    (dummy_tesseract_package / "tesseract_requirements.txt").write_text("packaging\n")

    for api_path in (declares_nothing, declares_what_we_have):
        chosen = venv_provision.resolve_python_executable(api_path)

        assert chosen != Path(sys.executable)
        assert chosen.is_relative_to(
            api_path.parent / venv_provision._MANAGED_VENV_NAME
        )


def test_builds_an_environment_for_dependencies_we_do_not_have(example_copy):
    """The case that needed `python_executable` filled in by hand before.

    `localpackage` needs a local package installed (``./helloworld``) that this
    interpreter does not have, and imports a sibling module shipped as
    package_data (``goodbyeworld``) which only resolves because the runtime puts
    the API's own directory on sys.path. The greeting proves both halves.

    Its requirement is a relative path, which is also a case
    `_caller_shortfall` has to decline to judge. So this covers falling through
    to a build as well.
    """
    api_path = example_copy("localpackage")

    with Tesseract.from_source(api_path) as tess:
        result = tess.apply({"name": "World"})

    assert "Hello World!" in result["message"], "local package dependency missing"
    assert "Goodbye World!" in result["message"], "package_data sibling missing"
    assert (api_path.parent / venv_provision._MANAGED_VENV_NAME).is_dir(), (
        "no environment was built"
    )


def test_an_environment_built_once_is_reused(dummy_tesseract_package):
    """The second serve must not install anything.

    Whatever provisioning costs, it should be paid once, not on every serve and
    certainly not on every endpoint call. That is why it happens before the
    process starts.

    """
    api_path = dummy_tesseract_package / "tesseract_api.py"
    (dummy_tesseract_package / "tesseract_requirements.txt").write_text("cowsay\n")

    first = venv_provision.resolve_python_executable(api_path)
    assert first.is_relative_to(
        dummy_tesseract_package / venv_provision._MANAGED_VENV_NAME
    )

    # Reuse means nothing gets installed, which a wall-clock budget cannot show:
    # re-running an install against an already-satisfied environment is fast
    # enough to pass one. Failing outright if provisioning is attempted is the
    # only assertion that tells the two apart.
    def provisioned(command, what):
        raise AssertionError(f"reprovisioned a good environment: {what}")

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(venv_provision, "_run", provisioned)
        assert venv_provision.resolve_python_executable(api_path) == first


def test_an_incomplete_environment_is_completed(example_copy):
    """A directory that looks like our environment but is not gets rebuilt.

    An interrupted build can leave one behind. Nothing is stamped, so there is
    no claim that it holds anything, and the next serve finishes the job rather
    than trusting the directory's existence.
    """
    api_path = example_copy("localpackage")
    venv = _environment_dir(api_path)

    venv_provision._create_venv(venv)
    assert not (venv / venv_provision._STAMP_NAME).exists()

    with Tesseract.from_source(api_path) as tess:
        assert "Hello World!" in tess.apply({"name": "World"})["message"]

    assert (venv / venv_provision._STAMP_NAME).is_file()


def test_a_removed_interpreter_is_not_trusted(example_copy):
    """A stamp on its own is not enough; the interpreter has to be there too."""
    api_path = example_copy("localpackage")
    venv = _environment_dir(api_path)

    stamp = venv_provision._expected_stamp(
        *venv_provision._declared_requirements(api_path)
    )

    venv_provision.resolve_python_executable(api_path)
    assert venv_provision._stamp_matches(venv, stamp)

    venv_provision._python_in(venv).unlink()

    assert not venv_provision._stamp_matches(venv, stamp)


def test_default_python_tracks_the_default_base_image():
    """Changing the default base image means updating DEFAULT_PYTHON."""
    assert (
        TesseractBuildConfig.model_fields["base_image"].default
        == "debian:bookworm-slim"
    ), "update DEFAULT_PYTHON to the new base image's Python"
    assert DEFAULT_PYTHON == "3.11"


def test_undeclared_python_matches_the_build(example_copy):
    """With no python_version, build on the default base image's Python.

    That is what `tesseract build` does, so a Tesseract that builds there serves
    here too: `univariate` pins `jax[cpu]==0.4.28`, which has no wheel past
    cp312.
    """
    for name in ("univariate", "localpackage"):
        api_path = example_copy(name)
        build_config, _ = venv_provision._declared_requirements(api_path)
        assert venv_provision._build_python_version(build_config) == DEFAULT_PYTHON


@pytest.mark.parametrize(
    "lockfile",
    [
        'lock-version = "1.0"\nrequires-python = ">=3.10"\n',
        'lock-version = "1.0"\nrequires-python = ">=3.12"\n',
        'lock-version = "1.0"\n',
    ],
)
def test_a_lockfile_python_range_is_not_used(dummy_tesseract_package, lockfile):
    """As in a container build, a lockfile's requires-python does not pick the Python.

    A lockfile excluding the default Python fails to install, as it would in
    `tesseract build`, rather than quietly building on another Python.
    """
    (dummy_tesseract_package / "tesseract_config.yaml").write_text(
        'name: "locked"\n'
        "build_config:\n"
        "  requirements:\n"
        "    provider: uv-pip\n"
        "    requirements_file: pylock.toml\n"
    )
    (dummy_tesseract_package / "pylock.toml").write_text(lockfile)
    build_config, _ = venv_provision._declared_requirements(
        dummy_tesseract_package / "tesseract_api.py"
    )

    assert venv_provision._build_python_version(build_config) == (DEFAULT_PYTHON)


@pytest.mark.parametrize(
    "lockfile, ok",
    [
        ('lock-version = "1.0"\nrequires-python = ">=3"\n', True),
        ('lock-version = "1.0"\n', True),
        ('lock-version = "1.0"\nrequires-python = "<3"\n', False),
    ],
)
def test_a_lockfile_must_allow_the_interpreter(tmp_path, lockfile, ok):
    """A lockfile whose requires-python excludes the interpreter fails, as in uv."""
    (tmp_path / "pylock.toml").write_text(lockfile)

    def check():
        venv_provision._check_lockfile_python(
            tmp_path / "pylock.toml", Path(sys.executable)
        )

    if ok:
        check()
    else:
        with pytest.raises(UserError, match=r"incompatible with pylock\.toml's"):
            check()


@pytest.mark.parametrize(
    "content",
    ['lock-version = "1.0"\nrequires-python = "not a range"\n', "lock-version = [\n"],
)
def test_a_broken_lockfile_is_reported(tmp_path, content):
    """A lockfile that cannot be read fails loudly rather than being skipped."""
    (tmp_path / "pylock.toml").write_text(content)
    with pytest.raises(UserError, match=r"pylock\.toml"):
        venv_provision._check_lockfile_python(
            tmp_path / "pylock.toml", Path(sys.executable)
        )


def test_an_unreadable_interpreter_version_is_reported(monkeypatch):
    """Output that is not a version fails clearly instead of being compared."""
    noisy = subprocess.CompletedProcess([], 0, stdout="hello from a .pth\n3.11.13\n")
    monkeypatch.setattr(venv_provision.subprocess, "run", lambda *a, **k: noisy)

    with pytest.raises(RuntimeError, match="Could not determine the version"):
        venv_provision._interpreter_version(Path(sys.executable))


def test_a_lockfile_excluding_the_default_python_fails(dummy_tesseract_package):
    """from_source refuses a conflicting lockfile instead of building on 3.11 anyway.

    Older uv would install it regardless, so this must not depend on uv's version.
    """
    (dummy_tesseract_package / "tesseract_config.yaml").write_text(
        'name: "locked"\n'
        "build_config:\n"
        "  requirements:\n"
        "    provider: uv-pip\n"
        "    requirements_file: pylock.toml\n"
    )
    (dummy_tesseract_package / "pylock.toml").write_text(
        'lock-version = "1.0"\nrequires-python = ">=3.12"\n'
    )

    with pytest.raises(UserError, match=r"Python 3\.11\.\d+, which is incompatible"):
        venv_provision.resolve_python_executable(
            dummy_tesseract_package / "tesseract_api.py"
        )


def test_changing_the_python_version_invalidates_the_stamp(dummy_tesseract_package):
    """Build settings are part of the stamp, not just the requirements file."""
    api_path = dummy_tesseract_package / "tesseract_api.py"
    before = venv_provision._expected_stamp(
        *venv_provision._declared_requirements(api_path)
    )

    (dummy_tesseract_package / "tesseract_config.yaml").write_text(
        'name: "pinned"\n'
        "build_config:\n"
        "  requirements:\n"
        "    provider: uv-pip\n"
        '    python_version: "3.12"\n'
    )
    after = venv_provision._expected_stamp(
        *venv_provision._declared_requirements(api_path)
    )

    assert before != after


def test_a_conda_tesseract_can_be_stamped(dummy_tesseract_package):
    """The stamp does not assume uv-pip settings exist."""
    (dummy_tesseract_package / "tesseract_config.yaml").write_text(
        'name: "conda"\nbuild_config:\n  requirements:\n    provider: conda\n'
    )
    (dummy_tesseract_package / "tesseract_environment.yaml").write_text(
        "dependencies: [python=3.12]\n"
    )

    venv_provision._expected_stamp(
        *venv_provision._declared_requirements(
            dummy_tesseract_package / "tesseract_api.py"
        )
    )


def test_an_up_to_date_environment_is_served_from_a_read_only_directory(
    dummy_tesseract_package,
):
    """Writability is only needed to build, not to use what is already built."""
    api_path = dummy_tesseract_package / "tesseract_api.py"
    built = venv_provision.resolve_python_executable(api_path)

    mode = dummy_tesseract_package.stat().st_mode
    dummy_tesseract_package.chmod(0o555)
    try:
        assert venv_provision.resolve_python_executable(api_path) == built
    finally:
        dummy_tesseract_package.chmod(mode)


def test_host_credentials_are_reported_as_ignored(
    dummy_tesseract_package, monkeypatch, caplog
):
    """from_source cannot use build secrets, so it must not stay silent about them."""
    (dummy_tesseract_package / "tesseract_config.yaml").write_text(
        'name: "private"\n'
        "build_config:\n"
        "  host_credentials:\n"
        "    - host: pkgs.example.com\n"
        "      secret_id: token\n"
    )

    class Built(Exception):
        pass

    def build(*args):
        raise Built

    monkeypatch.setattr(venv_provision, "_build_pip_venv", build)
    with caplog.at_level(logging.WARNING, logger="tesseract"), pytest.raises(Built):
        venv_provision.resolve_python_executable(
            dummy_tesseract_package / "tesseract_api.py"
        )

    assert "host_credentials" in caplog.text


def test_a_runtime_dependency_change_invalidates_the_stamp(
    dummy_tesseract_package, monkeypatch
):
    """An SDK upgrade that only moves the runtime's dependency floors rebuilds."""
    declared = venv_provision._declared_requirements(
        dummy_tesseract_package / "tesseract_api.py"
    )
    before = venv_provision._expected_stamp(*declared)

    monkeypatch.setattr(
        venv_provision, "get_runtime_dependencies", lambda: ["numpy>=99"]
    )

    assert venv_provision._expected_stamp(*declared) != before


def test_edits_to_a_local_package_need_no_rebuild(example_copy):
    """Local directory requirements are installed editable."""
    api_path = example_copy("localpackage")
    python = venv_provision.resolve_python_executable(api_path)

    module = api_path.parent / "helloworld" / "helloworld.py"
    module.write_text(module.read_text() + "\nEDITED = True\n")

    result = subprocess.run(
        [python, "-c", "import helloworld; print(helloworld.EDITED)"],
        capture_output=True,
        text=True,
        env={
            k: v
            for k, v in os.environ.items()
            if k not in venv_provision.SCRUBBED_IMPORT_VARS
        },
        check=False,
    )
    assert result.stdout.strip() == "True", result.stderr


def test_concurrent_resolves_build_once(dummy_tesseract_package, monkeypatch):
    """A second process waiting on the lock uses the first one's environment."""
    import threading

    api_path = dummy_tesseract_package / "tesseract_api.py"
    builds = []

    def build(dest, build_config, requirements_file):
        builds.append(dest)
        time.sleep(0.5)
        return _fake_build(dest, build_config, requirements_file)

    monkeypatch.setattr(venv_provision, "_build_pip_venv", build)
    threads = [
        threading.Thread(
            target=venv_provision.resolve_python_executable, args=(api_path,)
        )
        for _ in range(2)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert len(builds) == 1


def test_build_env_reaches_every_install_step(dummy_tesseract_package, monkeypatch):
    """`build_config.build_env` applies to the build here as in a container."""
    (dummy_tesseract_package / "tesseract_config.yaml").write_text(
        'name: "tuned"\n'
        "build_config:\n"
        "  build_env:\n"
        "    UV_INDEX_STRATEGY: unsafe-best-match\n"
    )
    (dummy_tesseract_package / "tesseract_requirements.txt").write_text("cowsay\n")
    envs = []

    def run(command, what, *, cwd=None, env=None):
        envs.append((what, env))

    monkeypatch.setattr(venv_provision, "_run", run)
    venv_provision._build_pip_venv(
        dummy_tesseract_package / venv_provision._MANAGED_VENV_NAME,
        *venv_provision._declared_requirements(
            dummy_tesseract_package / "tesseract_api.py"
        ),
    )

    assert envs
    for what, env in envs:
        assert env == {"UV_INDEX_STRATEGY": "unsafe-best-match"}, what


def test_changing_build_env_invalidates_the_stamp(dummy_tesseract_package):
    api_path = dummy_tesseract_package / "tesseract_api.py"
    before = venv_provision._expected_stamp(
        *venv_provision._declared_requirements(api_path)
    )
    (dummy_tesseract_package / "tesseract_config.yaml").write_text(
        'name: "tuned"\nbuild_config:\n  build_env:\n    UV_PRERELEASE: allow\n'
    )

    assert (
        venv_provision._expected_stamp(*venv_provision._declared_requirements(api_path))
        != before
    )


def test_config_env_reaches_the_tesseract(dummy_tesseract_package, monkeypatch):
    """The config's `env` is set as in a container; an explicit value wins."""
    (dummy_tesseract_package / "tesseract_config.yaml").write_text(
        'name: "envy"\nenv:\n  FROM_CONFIG: "1"\n  OVERRIDDEN: config\n'
    )
    seen = {}

    class Captured(Exception):
        pass

    def runtime_env(api_path, *, environment, **kwargs):
        seen.update(environment)
        raise Captured

    monkeypatch.setattr(local_client, "_runtime_env", runtime_env)
    with pytest.raises(Captured):
        local_client.serve(
            dummy_tesseract_package / "tesseract_api.py",
            python_executable=sys.executable,
            environment={"OVERRIDDEN": "explicit"},
        )

    assert seen == {"FROM_CONFIG": "1", "OVERRIDDEN": "explicit"}


def test_a_rebuild_drops_packages_no_longer_declared(dummy_tesseract_package):
    """A stale environment is rebuilt from scratch, not installed over."""
    api_path = dummy_tesseract_package / "tesseract_api.py"
    requirements = dummy_tesseract_package / "tesseract_requirements.txt"

    def has_cowsay(python: Path) -> bool:
        env = {
            k: v
            for k, v in os.environ.items()
            if k not in venv_provision.SCRUBBED_IMPORT_VARS
        }
        return (
            subprocess.run(
                [python, "-c", "import cowsay"], env=env, check=False
            ).returncode
            == 0
        )

    requirements.write_text("cowsay\n")
    assert has_cowsay(venv_provision.resolve_python_executable(api_path))

    requirements.write_text("")
    assert not has_cowsay(venv_provision.resolve_python_executable(api_path))


def test_a_stale_environment_outlives_the_tesseract_running_from_it(
    dummy_tesseract_package, monkeypatch
):
    """Changing the requirements while a Tesseract is served leaves its environment be.

    The rebuild goes into a new environment beside the old one, which is only
    deleted by a build after the Tesseract running from it is gone. Rebuilding
    in place used to delete the environment out from under it.
    """
    api_path = dummy_tesseract_package / "tesseract_api.py"
    requirements = dummy_tesseract_package / "tesseract_requirements.txt"
    root = dummy_tesseract_package / venv_provision._MANAGED_VENV_NAME

    with Tesseract.from_source(api_path) as tess:
        served_from = _environment_dir(api_path)
        assert served_from.is_dir()

        # Only the served environment needs to be real.
        monkeypatch.setattr(venv_provision, "_build_pip_venv", _fake_build)
        requirements.write_text("packaging\n")
        rebuilt = venv_provision.resolve_python_executable(api_path)

        assert not rebuilt.is_relative_to(served_from)
        assert (root / venv_provision._CURRENT_NAME).read_text() == (
            _environment_dir(api_path).name
        )
        assert venv_provision._stamp_matches(
            served_from, venv_provision._read_stamp(served_from)
        )
        a = np.array([1.0, 2.0], dtype=np.float32)
        result = tess.apply({"a": a, "b": a, "s": 1.0})
        np.testing.assert_array_equal(result["result"], 2 * a)

    requirements.write_text("packaging>=1\n")
    venv_provision.resolve_python_executable(api_path)

    assert not served_from.exists()
    assert not venv_provision._in_use_lock_path(served_from).exists()


def test_only_environments_nobody_holds_are_pruned(
    dummy_tesseract_package, monkeypatch
):
    """A build deletes every other environment, unless something holds it."""
    api_path = dummy_tesseract_package / "tesseract_api.py"
    requirements = dummy_tesseract_package / "tesseract_requirements.txt"
    monkeypatch.setattr(venv_provision, "_build_pip_venv", _fake_build)

    requirements.write_text("held\n")
    held = venv_provision.acquire_environment(api_path)
    requirements.write_text("released\n")
    released = venv_provision.acquire_environment(api_path)
    released.release()
    # The way a caller handed only an interpreter holds its environment.
    held_by_interpreter = venv_provision.hold_environment(released.python_executable)

    requirements.write_text("newest\n")
    venv_provision.acquire_environment(api_path).release()
    assert held.python_executable.is_file()
    assert released.python_executable.is_file()

    held.release()
    held_by_interpreter.release()
    requirements.write_text("newer still\n")
    venv_provision.acquire_environment(api_path).release()
    assert not held.python_executable.exists()
    assert not released.python_executable.exists()

    # An interpreter we did not build holds nothing, and needs nothing held.
    assert venv_provision.hold_environment(sys.executable).lock_fd is None


def test_an_environment_in_the_old_layout_is_replaced(
    dummy_tesseract_package, monkeypatch
):
    """SDKs before per-stamp environments built straight into `.tesseract-venv`."""
    api_path = dummy_tesseract_package / "tesseract_api.py"
    root = dummy_tesseract_package / venv_provision._MANAGED_VENV_NAME
    _fake_build(root, None, None)
    (root / "pyvenv.cfg").write_text("home = /usr/bin\n")
    venv_provision._write_stamp(root, "made by an older SDK")
    monkeypatch.setattr(venv_provision, "_build_pip_venv", _fake_build)

    python = venv_provision.resolve_python_executable(api_path)

    assert python == venv_provision._python_in(_environment_dir(api_path))
    assert not (root / "pyvenv.cfg").exists()
    assert not venv_provision._python_in(root).exists()


_HOLD_A_SHARED_LOCK = """
import sys
from pathlib import Path
from tesseract_core.sdk.file_lock import lock_file

lock = lock_file(Path(sys.argv[1]), shared=True)
print("locked", flush=True)
sys.stdin.read()
"""


def test_shared_locks_exclude_only_exclusive_ones(tmp_path):
    """Across processes, since that is where locks have to work."""
    from tesseract_core.sdk.file_lock import lock_file

    path = tmp_path / "env.lock"
    holder = subprocess.Popen(
        [sys.executable, "-c", _HOLD_A_SHARED_LOCK, str(path)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert holder.stdout.readline().strip() == "locked"

        shared = lock_file(path, shared=True, blocking=False)
        assert shared is not None
        shared.release()
        assert lock_file(path, shared=False, blocking=False) is None
    finally:
        holder.communicate("")

    exclusive = lock_file(path, shared=False, blocking=False)
    assert exclusive is not None
    exclusive.release()


def test_a_failed_install_points_at_python_version(dummy_tesseract_package):
    """With no declared Python, an install failure says how to choose one."""
    (dummy_tesseract_package / "tesseract_requirements.txt").write_text(
        "tesseract-core-no-such-package==0.0.1\n"
    )

    with pytest.raises(RuntimeError, match="python_version"):
        venv_provision.resolve_python_executable(
            dummy_tesseract_package / "tesseract_api.py"
        )


def test_a_declared_python_version_applies_with_no_requirements(
    dummy_tesseract_package,
):
    """`python_version` is a property of the environment, not of its contents.

    A Tesseract can name the Python it wants and install nothing at all. The
    two used to be handled by separate paths, and the one for "nothing to
    install" quietly ignored the version.
    """
    (dummy_tesseract_package / "tesseract_config.yaml").write_text(
        'name: "pinned"\n'
        "build_config:\n"
        "  requirements:\n"
        "    provider: uv-pip\n"
        '    python_version: "3.11"\n'
    )
    (dummy_tesseract_package / "tesseract_requirements.txt").unlink()
    api_path = dummy_tesseract_package / "tesseract_api.py"

    build_config, requirements_file = venv_provision._declared_requirements(api_path)

    assert requirements_file is None, "there is no requirements file to install"
    assert venv_provision._build_python_version(build_config) == "3.11"


def test_conda_defaults_to_the_active_installation(monkeypatch):
    """The shell hook's CONDA_EXE names the conda to use."""
    from tesseract_core.sdk.config import RuntimeConfig

    monkeypatch.setenv("CONDA_EXE", "/opt/miniforge/bin/conda")
    assert RuntimeConfig().conda_executable == ("/opt/miniforge/bin/conda",)

    monkeypatch.delenv("CONDA_EXE")
    assert RuntimeConfig().conda_executable == ("conda",)


def test_a_missing_conda_is_reported(monkeypatch):
    from tesseract_core.sdk.config import RuntimeConfig

    monkeypatch.setenv("CONDA_EXE", "/nonexistent/conda")
    monkeypatch.setattr(venv_provision, "get_sdk_config", RuntimeConfig)

    with pytest.raises(RuntimeError, match="TESSERACT_CONDA_EXECUTABLE"):
        venv_provision._conda()


def test_conda_without_its_environment_file_is_reported(dummy_tesseract_package):
    """Declaring conda and providing no environment file is an error.

    The pip provider can build an environment with only the runtime in it, so a
    missing requirements file is fine there. conda cannot: a build copies
    `tesseract_environment.yaml` into the image and runs `conda env create
    --file` on it. Building a uv environment instead would ignore the provider
    the Tesseract asked for.

    An *empty* file is a different matter and not checked here: conda accepts
    one and creates an environment from it, so that is left to conda.
    """
    (dummy_tesseract_package / "tesseract_config.yaml").write_text(
        'name: "condaless"\nbuild_config:\n  requirements:\n    provider: conda\n'
    )
    api_path = dummy_tesseract_package / "tesseract_api.py"

    with pytest.raises(UserError, match=r"tesseract_environment\.yaml"):
        venv_provision.resolve_python_executable(api_path)


def test_a_missing_config_is_reported(dummy_tesseract_package):
    """No config means no way to tell what to install, so say so.

    The runtime itself never reads `tesseract_config.yaml`, so this could serve
    on the caller's interpreter instead. But then a `tesseract_requirements.txt`
    sitting next to the api file would be silently ignored, and `tesseract
    build` would reject the same directory anyway.
    """
    api_path = dummy_tesseract_package / "tesseract_api.py"
    (dummy_tesseract_package / "tesseract_config.yaml").unlink()

    with pytest.raises(UserError, match=r"tesseract_config\.yaml"):
        venv_provision.resolve_python_executable(api_path)


def test_a_broken_config_is_reported_not_worked_around(dummy_tesseract_package):
    """A config `tesseract build` would reject should fail here too.

    Serving from source is usually the step before building, so a malformed
    `tesseract_config.yaml` is something the user is about to hit anyway.
    Carrying on with this interpreter would hide it.
    """
    api_path = dummy_tesseract_package / "tesseract_api.py"
    for content in ("name: [unclosed\n", ""):
        (dummy_tesseract_package / "tesseract_config.yaml").write_text(content)

        with pytest.raises(UserError, match=r"tesseract_config\.yaml"):
            venv_provision.resolve_python_executable(api_path)


def test_an_explicit_interpreter_skips_resolution(dummy_tesseract_package):
    """Naming an interpreter means using it, not stating a preference.

    The requirement here is one this environment does not have, so resolving
    would build a `.venv`. Naming an interpreter has to stop that happening. An
    explicit argument should win, and this is also the escape hatch that every
    "could not provision" message points at.
    """
    api_path = dummy_tesseract_package / "tesseract_api.py"
    (dummy_tesseract_package / "tesseract_requirements.txt").write_text("cowsay\n")

    with Tesseract.from_source(api_path, python_executable=sys.executable) as tess:
        assert tess.health()["status"] == "ok"

    assert not (dummy_tesseract_package / venv_provision._MANAGED_VENV_NAME).exists()


class _StopAfterPythonChosen(Exception):
    pass


@pytest.mark.parametrize(
    "build_config, warns",
    [
        (TesseractBuildConfig(), True),
        (
            TesseractBuildConfig.model_validate(
                {"requirements": {"provider": "uv-pip", "python_version": "3.11"}}
            ),
            False,
        ),
        (
            TesseractBuildConfig.model_validate(
                {"requirements": {"provider": "uv-pip", "python_version": "3.13"}}
            ),
            False,
        ),
        (TesseractBuildConfig(inherit_base_image_packages=True), False),
    ],
)
def test_building_on_the_default_python_warns_it_will_change(
    tmp_path, monkeypatch, caplog, build_config, warns
):
    """from_source warns only when it falls back to the default image's Python."""

    def stop(*args, **kwargs):
        raise _StopAfterPythonChosen

    monkeypatch.setattr(venv_provision, "_create_venv", stop)
    with (
        caplog.at_level(logging.WARNING, logger="tesseract"),
        pytest.raises(_StopAfterPythonChosen),
    ):
        venv_provision._build_pip_venv(tmp_path / "env", build_config, None)

    warned = [
        r for r in caplog.records if "python_version is not set" in r.getMessage()
    ]
    assert bool(warned) is warns
    if warns:
        message = warned[0].getMessage()
        assert f"Python {DEFAULT_PYTHON}" in message
        assert "`python_version` field" in message
