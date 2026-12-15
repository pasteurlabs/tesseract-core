# Copyright 2025 Pasteur Labs. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""GPU tests for the nixl device transport: real cross-process NIXL transfers.

Run on a GPU machine with NIXL installed::

    pytest tests/test_nixl.py -m gpu

A process cannot READ from its own NIXL agent, so these tests run the producer
and consumer in separate processes, either as a spawned pair sharing a
rendezvous directory or as a client and a Tesseract served in a subprocess. They
are skipped where CuPy or NIXL is unavailable.
"""

from __future__ import annotations

import multiprocessing
import os
import queue as queue_mod
import tempfile
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

try:
    import cupy  # noqa: F401

    _CUPY = True
except Exception:  # noqa: BLE001 -- capability probe; failure modes vary by host
    _CUPY = False

try:
    from tesseract_core.runtime.cuda.nixl import _import_nixl_api

    _import_nixl_api()
    _NIXL_ERROR = None
except Exception as exc:  # noqa: BLE001 -- capability probe; failure modes vary by host
    _NIXL_ERROR = f"{type(exc).__name__}: {exc}"

pytestmark = pytest.mark.gpu

requires_nixl = pytest.mark.skipif(
    not _CUPY or _NIXL_ERROR is not None,
    reason=f"requires CuPy and NIXL (NIXL: {_NIXL_ERROR})",
)

_TIMEOUT = 120


def _producer_main(rendezvous, ready_path, done_path, result_q):
    try:
        import cupy as cp
        import meteorjson

        from tesseract_core.runtime.cuda import nixl as N

        cp.cuda.Device(0).use()
        arr = (cp.arange(4096, dtype=cp.float32) % 997.0).reshape(64, 64)
        group = N.NixlExportGroup()
        try:
            arraydict = N.dump_nixl_arraydict(arr, group)
            with open(rendezvous, "wb") as f:
                f.write(meteorjson.dumps(arraydict))
        finally:
            # Let the consumer stop waiting even if the export failed.
            open(ready_path, "w").close()
        # Keep the export alive until the consumer has read it.
        while not os.path.exists(done_path):
            pass
        group.release()
        result_q.put(("PRODUCER_OK", None))
    except Exception:  # noqa: BLE001 -- report any worker failure to the parent
        result_q.put(("PRODUCER_ERROR", traceback.format_exc()))


def _consumer_main(rendezvous, ready_path, done_path, result_q):
    try:
        import meteorjson

        from tesseract_core.runtime.cuda import nixl as N
        from tesseract_core.runtime.cuda.arrays import DeviceArray

        while not os.path.exists(ready_path):
            pass
        with open(rendezvous, "rb") as f:
            arraydict = meteorjson.loads(f.read())

        try:
            out = N.load_nixl_arraydict(arraydict)
            host = out.copy_to_host()
        finally:
            # Let the producer stop waiting even if the read failed.
            open(done_path, "w").close()

        result_q.put(
            (
                "CONSUMER_OK",
                {
                    "is_device_array": isinstance(out, DeviceArray),
                    "has_cai": hasattr(out, "__cuda_array_interface__"),
                    "values": host,
                },
            )
        )
    except Exception:  # noqa: BLE001 -- report any worker failure to the parent
        result_q.put(("CONSUMER_ERROR", traceback.format_exc()))


def _run_cross_process():
    ctx = multiprocessing.get_context("spawn")
    result_q = ctx.Queue()
    with tempfile.TemporaryDirectory() as d:
        rendezvous = os.path.join(d, "arraydict.json")
        ready_path = os.path.join(d, "ready")
        done_path = os.path.join(d, "done")
        producer = ctx.Process(
            target=_producer_main,
            args=(rendezvous, ready_path, done_path, result_q),
        )
        consumer = ctx.Process(
            target=_consumer_main,
            args=(rendezvous, ready_path, done_path, result_q),
        )
        producer.start()
        consumer.start()
        results = {}
        try:
            for _ in range(2):
                try:
                    status, payload = result_q.get(timeout=_TIMEOUT)
                except queue_mod.Empty:
                    raise AssertionError("nixl cross-process test timed out") from None
                if status.endswith("ERROR"):
                    raise AssertionError(f"{status}:\n{payload}")
                results[status] = payload
        finally:
            consumer.join(timeout=_TIMEOUT)
            producer.join(timeout=_TIMEOUT)
            for proc in (consumer, producer):
                if proc.is_alive():
                    proc.terminate()
                    proc.join(timeout=5)
        return results["CONSUMER_OK"]


@requires_nixl
def test_cross_process_nixl_read():
    """A NIXL READ moves a GPU array to a fresh, framework-agnostic wrapper."""
    result = _run_cross_process()

    # The consumer-facing object is the same wrapper cuda_ipc returns.
    assert result["is_device_array"]
    assert result["has_cai"]

    expected = (np.arange(4096, dtype=np.float32) % 997.0).reshape(64, 64)
    np.testing.assert_array_equal(result["values"], expected)


# Doubles x with CuPy, so both the input and the output stay on the GPU.
_DOUBLE_API_CODE = """
import cupy as cp
from pydantic import BaseModel
from tesseract_core.runtime import Array, Float32

class InputSchema(BaseModel):
    x: Array[(None,), Float32]

class OutputSchema(BaseModel):
    y: Array[(None,), Float32]

def apply(inputs: InputSchema) -> OutputSchema:
    return OutputSchema(y=cp.asarray(inputs.x) * 2.0)
"""


@requires_nixl
def test_resolve_gpu_transport_uses_nixl_when_it_works(free_port, serve_in_subprocess):
    """A client that did not ask for a transport uses nixl once it checked it works.

    Host copies are forbidden throughout (see ``forbid_device_host_copy``), so
    the input and the output both cross over NIXL.
    """
    import warnings

    import cupy

    from tesseract_core.runtime.cuda.arrays import DeviceArray
    from tesseract_core.sdk.tesseract import Tesseract

    with tempfile.TemporaryDirectory() as tmpdir:
        api_path = Path(tmpdir) / "tesseract_api.py"
        api_path.write_text(_DOUBLE_API_CODE)

        server_env = {"TESSERACT_GPU_TRANSPORT": "nixl"}
        with serve_in_subprocess(api_path, free_port, env=server_env) as url:
            remote = Tesseract.from_url(url)
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                transport = remote.resolve_gpu_transport()
            assert transport == "nixl"

            # Repeated calls exercise the client re-adding the server's agent,
            # whose metadata changes as it registers each response's exports.
            # The largest array is above _PARALLEL_MIN_BYTES, so it crosses
            # in parallel reads.
            for n in (4, 1000, 0, 5_000_000):
                x = cupy.arange(n, dtype=cupy.float32)
                result = remote.with_encoding(gpu_transport=transport).apply({"x": x})
                assert isinstance(result["y"], DeviceArray)
                np.testing.assert_allclose(
                    result["y"].copy_to_host(), cupy.asnumpy(x) * 2.0, rtol=1e-6
                )


@requires_nixl
def test_concurrent_calls_over_nixl(free_port, serve_in_subprocess):
    """Concurrent calls through one client each get their own exports back."""
    import cupy

    from tesseract_core.sdk.tesseract import Tesseract

    with tempfile.TemporaryDirectory() as tmpdir:
        api_path = Path(tmpdir) / "tesseract_api.py"
        api_path.write_text(_DOUBLE_API_CODE)

        server_env = {"TESSERACT_GPU_TRANSPORT": "nixl"}
        with serve_in_subprocess(api_path, free_port, env=server_env) as url:
            remote = Tesseract.from_url(url).with_encoding(gpu_transport="nixl")

            def call(i):
                cupy.cuda.Device(0).use()
                x = cupy.full(256, i, dtype=cupy.float32)
                y = remote.apply({"x": x})["y"].copy_to_host()
                return i, y

            with ThreadPoolExecutor(max_workers=8) as pool:
                results = list(pool.map(call, range(32)))

            for i, y in results:
                np.testing.assert_array_equal(y, np.full(256, 2.0 * i, np.float32))


@requires_nixl
def test_concurrent_calls_sending_one_array_over_nixl(free_port, serve_in_subprocess):
    """Concurrent calls can send the same device array."""
    import cupy

    from tesseract_core.sdk.tesseract import Tesseract

    with tempfile.TemporaryDirectory() as tmpdir:
        api_path = Path(tmpdir) / "tesseract_api.py"
        api_path.write_text(_DOUBLE_API_CODE)

        server_env = {"TESSERACT_GPU_TRANSPORT": "nixl"}
        with serve_in_subprocess(api_path, free_port, env=server_env) as url:
            remote = Tesseract.from_url(url).with_encoding(gpu_transport="nixl")
            cupy.cuda.Device(0).use()
            x = cupy.arange(256, dtype=cupy.float32)

            def call(_):
                cupy.cuda.Device(0).use()
                return remote.apply({"x": x})["y"].copy_to_host()

            with ThreadPoolExecutor(max_workers=8) as pool:
                results = list(pool.map(call, range(32)))

            for y in results:
                np.testing.assert_array_equal(y, 2.0 * np.arange(256, dtype=np.float32))


_CALLS_PER_CLIENT = 8


def _client_main(url, client, barrier, result_q):
    try:
        import cupy

        from tesseract_core.sdk.tesseract import Tesseract

        cupy.cuda.Device(0).use()
        remote = Tesseract.from_url(url).with_encoding(gpu_transport="nixl")
        # Start calling together, so the clients' calls overlap on the server.
        barrier.wait(timeout=_TIMEOUT)
        for call in range(_CALLS_PER_CLIENT):
            value = client * _CALLS_PER_CLIENT + call
            x = cupy.full(256, value, dtype=cupy.float32)
            y = remote.apply({"x": x})["y"].copy_to_host()
            result_q.put(("CLIENT_OK", (value, y)))
    except Exception:  # noqa: BLE001 -- report any worker failure to the parent
        result_q.put(("CLIENT_ERROR", traceback.format_exc()))


@requires_nixl
@pytest.mark.parametrize("ucx_tls", [None, "tcp,cuda_copy,self"], ids=["any", "tcp"])
def test_concurrent_calls_over_nixl_from_several_clients(
    free_port, serve_in_subprocess, monkeypatch, ucx_tls
):
    """Concurrent calls from several client processes each get their own exports back.

    Each client process has its own NIXL agent, so unlike the calls through one
    client above, the server's reads from them do not take turns.

    With UCX limited to TCP, the processes cannot use CUDA IPC, as between a
    container and its host or across hosts. A read over TCP then needs the
    producer to answer it.
    """
    if ucx_tls is not None:
        # The server and the clients are new processes, which inherit it.
        monkeypatch.setenv("UCX_TLS", ucx_tls)
    num_clients = 4

    with tempfile.TemporaryDirectory() as tmpdir:
        api_path = Path(tmpdir) / "tesseract_api.py"
        api_path.write_text(_DOUBLE_API_CODE)

        server_env = {"TESSERACT_GPU_TRANSPORT": "nixl"}
        with serve_in_subprocess(api_path, free_port, env=server_env) as url:
            ctx = multiprocessing.get_context("spawn")
            barrier = ctx.Barrier(num_clients)
            result_q = ctx.Queue()
            clients = [
                ctx.Process(target=_client_main, args=(url, i, barrier, result_q))
                for i in range(num_clients)
            ]
            for proc in clients:
                proc.start()

            results = []
            try:
                for _ in range(num_clients * _CALLS_PER_CLIENT):
                    try:
                        status, payload = result_q.get(timeout=_TIMEOUT)
                    except queue_mod.Empty:
                        raise AssertionError(
                            "nixl client processes timed out"
                        ) from None
                    if status.endswith("ERROR"):
                        raise AssertionError(f"{status}:\n{payload}")
                    results.append(payload)
            finally:
                for proc in clients:
                    proc.join(timeout=_TIMEOUT)
                    if proc.is_alive():
                        proc.terminate()
                        proc.join(timeout=5)

    for value, y in results:
        np.testing.assert_array_equal(y, np.full(256, 2.0 * value, np.float32))
