# Copyright 2025 Pasteur Labs. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""GPU-free tests for the nixl device transport.

These cover the wire schema, the ``gpu_transport`` gating, the transport
registration, and how encode, decode and release drive a NIXL agent, using a fake
agent and the ``mocked_cuda`` runtime instead of a GPU and NIXL. The GPU tests in
``test_nixl.py`` cover real transfers.
"""

from __future__ import annotations

import collections
import sys
import threading

import numpy as np
import pytest
from cuda_fakes import FakeCudaArray

from tesseract_core.runtime.cuda import nixl as cuda_nixl


class FakeRegistration:
    def __init__(self, descs):
        self.descs = descs


class FakeNixlAgent:
    """Records how the transport drives a NIXL agent.

    Every remote agent it loads is named ``"producer"``, and loading it again
    while it is known fails, as in NIXL.
    """

    name = "local"

    def __init__(self, final_state="DONE"):
        self.final_state = final_state
        self.registered = []
        self.deregistered = []
        self.remote_agents = []
        self.removed_agents = []
        self.known_agents = set()
        self.xfers = []
        self.xfer_threads = []
        self.released_xfers = []

    def register_memory(self, descs, mem_type):
        assert mem_type == "VRAM"
        registration = FakeRegistration(descs)
        self.registered.append(registration)
        return registration

    def deregister_memory(self, registration):
        self.deregistered.append(registration)

    def get_agent_metadata(self):
        return b"agent-metadata"

    def add_remote_agent(self, metadata):
        if "producer" in self.known_agents:
            raise RuntimeError("NIXL_ERR_NOT_ALLOWED")
        self.known_agents.add("producer")
        self.remote_agents.append(metadata)
        # NIXL returns the name as bytes.
        return b"producer"

    def remove_remote_agent(self, name):
        self.known_agents.remove(name)
        self.removed_agents.append(name)

    def get_xfer_descs(self, descs, mem_type):
        assert mem_type == "VRAM"
        return ("remote", tuple(descs))

    def initialize_xfer(self, op, local, remote, peer, notif):
        handle = object()
        self.xfers.append((handle, op, local, remote, peer))
        self.xfer_threads.append(threading.current_thread().name)
        return handle

    def transfer(self, handle):
        pass

    def check_xfer_state(self, handle):
        return self.final_state

    def release_xfer_handle(self, handle):
        self.released_xfers.append(handle)


@pytest.fixture(autouse=True)
def fresh_parallel_reads(monkeypatch):
    """Let each test configure ``nixl_parallel_reads`` anew."""
    monkeypatch.setattr(cuda_nixl, "_PARALLEL_READS", None)


@pytest.fixture
def fake_agent(monkeypatch):
    agent = FakeNixlAgent()
    monkeypatch.setattr(cuda_nixl, "_EXPORT_AGENT", agent)
    monkeypatch.setattr(cuda_nixl, "_READ_AGENT", agent)
    monkeypatch.setattr(cuda_nixl, "_PARALLEL_READ_AGENT", agent)
    # Each test's fake agent starts without registrations.
    monkeypatch.setattr(cuda_nixl, "_EXPORTS", {})
    monkeypatch.setattr(cuda_nixl, "_EXPORT_USERS", collections.Counter())
    return agent


def _nixl_val(shape, dtype="float32"):
    """A nixl array dict for an array the fake producer exported on its device 3."""
    import pybase64

    return {
        "object_type": "array",
        "shape": list(shape),
        "dtype": dtype,
        "data": {
            "buffer": f"producer:{pybase64.b64encode_as_string(b'meta')}:{0x7000}:3",
            "encoding": "nixl",
        },
    }


def test_nixl_registered_as_transport():
    """The nixl backend is discoverable by name and advertises cross-host reach."""
    from tesseract_core.runtime.device_transport import DeviceTransport, get_transport

    transport = get_transport("nixl")
    assert transport.name == "nixl"
    assert transport.reach == "both"
    assert isinstance(transport, DeviceTransport)


@pytest.mark.parametrize("buffer", ["tesseract-12-ab3f:YWJj:139872:0", ":::"])
def test_nixl_array_schema_accepts_valid_descriptors(buffer):
    from tesseract_core.runtime.array_encoding import NixlArrayData

    # <agent_name>:<agent_meta_b64>:<address>:<device>, or ":::" for an empty array
    data = NixlArrayData(buffer=buffer, encoding="nixl")
    assert data.encoding == "nixl"


@pytest.mark.parametrize(
    "bad",
    [
        "notpacked",
        "YWJj:12:0",
        "p:YWJj:12",
        "p:YWJj:ZGVm:0",
        "p:YWJj:12:x",
        ":YWJj:12:0",
        "p::12:0",
        "::",
        "a b:YWJj:1:0",
    ],
)
def test_nixl_array_schema_rejects_malformed(bad):
    from pydantic import ValidationError

    from tesseract_core.runtime.array_encoding import NixlArrayData

    with pytest.raises(ValidationError):
        NixlArrayData(buffer=bad, encoding="nixl")


def test_nixl_gated_behind_gpu_transport_config():
    """Nixl is offered only when ``gpu_transport`` selects it."""
    from tesseract_core.runtime import config
    from tesseract_core.runtime.file_interactions import available_gpu_transports

    config.update_config(gpu_transport="none")
    assert "nixl" not in available_gpu_transports()

    config.update_config(gpu_transport="nixl")
    assert "nixl" in available_gpu_transports()


def test_output_to_bytes_rejects_nixl_by_default():
    from tesseract_core.runtime import config, file_interactions

    config.update_config(gpu_transport="none")
    with pytest.raises(ValueError, match=r"Unsupported GPU transport nixl"):
        file_interactions.output_to_bytes({"y": 1}, "json+base64", gpu_transport="nixl")


def test_export_group_is_falsy_until_it_holds_an_export(mocked_cuda, fake_agent):
    """A server keeps a response's session only while it holds exports."""
    from tesseract_core.runtime.device_transport import get_transport

    transport = get_transport("nixl")
    group = transport.new_exports()
    assert not group

    transport.register(FakeCudaArray((4,)), group)
    assert group

    transport.release(group)
    assert not group


def test_register_requires_a_session(mocked_cuda, fake_agent):
    from tesseract_core.runtime.device_transport import get_transport

    with pytest.raises(ValueError, match="new_exports"):
        get_transport("nixl").register(FakeCudaArray((4,)))


def test_dump_registers_syncs_and_keeps_the_array(mocked_cuda, fake_agent):
    import pybase64

    arr = FakeCudaArray((2, 3), data_ptr=0x4000)
    group = cuda_nixl.NixlExportGroup()
    out = cuda_nixl.dump_nixl_arraydict(arr, group)

    assert out["shape"] == [2, 3]
    assert out["dtype"] == "float32"
    assert out["data"]["encoding"] == "nixl"
    name, meta_b64, address, device = out["data"]["buffer"].split(":")
    assert name == "local"
    assert pybase64.b64decode(meta_b64) == b"agent-metadata"
    assert (int(address), int(device)) == (0x4000, 0)

    # The array's own bytes are registered, and the array is kept until release.
    [registration] = fake_agent.registered
    assert registration.descs == [(0x4000, 24, 0, "")]
    assert [a for _key, a in group.exports] == [arr]
    # Producer kernels must finish before another process reads the memory.
    assert mocked_cuda.calls["sync"]

    group.release()
    assert fake_agent.deregistered == [registration]
    assert not group.exports


def test_exports_of_one_array_share_a_registration(mocked_cuda, fake_agent):
    """Concurrent calls sending one array must not register its memory twice."""
    arr = FakeCudaArray((2, 3), data_ptr=0x4000)
    first, second = cuda_nixl.NixlExportGroup(), cuda_nixl.NixlExportGroup()
    # Twice in one message, as when one array is passed for two inputs, and
    # once more in a concurrent message.
    cuda_nixl.dump_nixl_arraydict(arr, first)
    cuda_nixl.dump_nixl_arraydict(arr, first)
    cuda_nixl.dump_nixl_arraydict(arr, second)

    [registration] = fake_agent.registered
    first.release()
    assert fake_agent.deregistered == []
    second.release()
    assert fake_agent.deregistered == [registration]

    # Once deregistered, the memory is registered afresh.
    third = cuda_nixl.NixlExportGroup()
    cuda_nixl.dump_nixl_arraydict(arr, third)
    assert len(fake_agent.registered) == 2
    third.release()


def test_empty_array_crosses_without_nixl(mocked_cuda, monkeypatch):
    """An empty array has no memory to register, so NIXL is never touched."""

    def no_agent():
        raise AssertionError("an empty array must not create a NIXL agent")

    monkeypatch.setattr(cuda_nixl, "_get_export_agent", no_agent)
    monkeypatch.setattr(cuda_nixl, "_get_read_agent", no_agent)

    group = cuda_nixl.NixlExportGroup()
    out = cuda_nixl.dump_nixl_arraydict(FakeCudaArray((0, 3), data_ptr=0), group)
    assert out["data"]["buffer"] == ":::"
    assert not group

    arr = cuda_nixl.load_nixl_arraydict(out)
    assert arr.shape == (0, 3)
    assert arr.nbytes == 0


def test_empty_descriptor_for_a_non_empty_array_is_rejected(mocked_cuda):
    val = {
        "object_type": "array",
        "shape": [3],
        "dtype": "float32",
        "data": {"buffer": ":::", "encoding": "nixl"},
    }
    with pytest.raises(ValueError, match="descriptor is empty"):
        cuda_nixl.load_nixl_arraydict(val)


def test_load_reads_onto_the_active_device(mocked_cuda, fake_agent):
    """The consumer reads into its own buffer on its active device and cleans up."""
    mocked_cuda.current_device = 2
    arr = cuda_nixl.load_nixl_arraydict(_nixl_val((4,), "float64"))

    assert arr.device == 2
    assert arr.shape == (4,)
    assert arr.dtype == np.float64
    assert mocked_cuda.calls["malloc"] == [32]
    assert fake_agent.remote_agents == [b"meta"]

    [(handle, op, _local, remote, peer)] = fake_agent.xfers
    assert op == "READ"
    # The producer's buffer, on the producer's device, with the array's size.
    assert remote == ("remote", ((0x7000, 32, 3),))
    assert peer == "producer"
    # The transfer handle, the local registration and the producer are all
    # released.
    assert fake_agent.released_xfers == [handle]
    assert fake_agent.deregistered == fake_agent.registered
    assert fake_agent.removed_agents == ["producer"]


def test_decoding_never_unpickles(mocked_cuda, fake_agent, monkeypatch):
    """A message from another process must not be able to run code here."""
    import pickle

    def refuse(*args, **kwargs):
        raise AssertionError("decoding a nixl array must not unpickle")

    monkeypatch.setattr(pickle, "loads", refuse)
    monkeypatch.setattr(fake_agent, "deserialize_descs", refuse, raising=False)
    cuda_nixl.load_nixl_arraydict(_nixl_val((2,)))


def test_failed_transfer_frees_the_buffer(mocked_cuda, fake_agent):
    fake_agent.final_state = "ERR"
    with pytest.raises(RuntimeError, match="nixl transfer failed"):
        cuda_nixl.load_nixl_arraydict(_nixl_val((4,)))

    assert len(mocked_cuda.calls["free"]) == 1
    assert len(fake_agent.released_xfers) == 1
    assert fake_agent.deregistered == fake_agent.registered
    assert fake_agent.removed_agents == ["producer"]


def test_large_array_is_read_in_parallel_spans(mocked_cuda, fake_agent, monkeypatch):
    """An array of at least _PARALLEL_MIN_BYTES is split into reads on the read pool."""
    from tesseract_core.runtime import config

    monkeypatch.setattr(cuda_nixl, "_PARALLEL_MIN_BYTES", 0)
    config.update_config(nixl_parallel_reads=4)
    mocked_cuda.current_device = 2
    cuda_nixl.load_nixl_arraydict(_nixl_val((16,)))

    [owned_ptr] = [desc[0] for desc in fake_agent.registered[0].descs]
    spans = sorted(
        (remote[1][0], local[1][0]) for _, _, local, remote, _ in fake_agent.xfers
    )
    assert spans == [
        ((0x7000 + offset, 16, 3), (owned_ptr + offset, 16, 2))
        for offset in (0, 16, 32, 48)
    ]
    assert all(
        name.startswith("tesseract-nixl-read") for name in fake_agent.xfer_threads
    )
    assert len(fake_agent.released_xfers) == 4
    assert fake_agent.deregistered == fake_agent.registered
    assert fake_agent.removed_agents == ["producer"]


def test_exports_and_reads_use_separate_agents(mocked_cuda, monkeypatch):
    """No agent both exports and reads, and only split reads use the parallel-read agent."""
    from tesseract_core.runtime import config

    export, read, parallel = FakeNixlAgent(), FakeNixlAgent(), FakeNixlAgent()
    monkeypatch.setattr(cuda_nixl, "_EXPORT_AGENT", export)
    monkeypatch.setattr(cuda_nixl, "_READ_AGENT", read)
    monkeypatch.setattr(cuda_nixl, "_PARALLEL_READ_AGENT", parallel)
    monkeypatch.setattr(cuda_nixl, "_EXPORTS", {})
    monkeypatch.setattr(cuda_nixl, "_EXPORT_USERS", collections.Counter())
    monkeypatch.setattr(cuda_nixl, "_PARALLEL_MIN_BYTES", 64)
    config.update_config(nixl_parallel_reads=4)

    group = cuda_nixl.NixlExportGroup()
    cuda_nixl.dump_nixl_arraydict(FakeCudaArray((8,)), group)
    group.release()
    assert len(export.registered) == len(export.deregistered) == 1

    cuda_nixl.load_nixl_arraydict(_nixl_val((8,)))
    assert (len(read.xfers), len(parallel.xfers)) == (1, 0)

    cuda_nixl.load_nixl_arraydict(_nixl_val((16,)))
    assert (len(read.xfers), len(parallel.xfers)) == (1, 4)

    assert not export.xfers
    assert not export.remote_agents


def test_parallel_spans_cover_an_uneven_array(fake_agent, monkeypatch):
    from tesseract_core.runtime import config

    monkeypatch.setattr(cuda_nixl, "_PARALLEL_MIN_BYTES", 0)
    config.update_config(nixl_parallel_reads=3)
    assert cuda_nixl._read_spans(40) == [(0, 14), (14, 14), (28, 12)]

    monkeypatch.setattr(cuda_nixl, "_PARALLEL_MIN_BYTES", 41)
    assert cuda_nixl._read_spans(40) == [(0, 40)]


def test_failed_parallel_read_waits_for_every_read(
    mocked_cuda, fake_agent, monkeypatch
):
    from tesseract_core.runtime import config

    monkeypatch.setattr(cuda_nixl, "_PARALLEL_MIN_BYTES", 0)
    config.update_config(nixl_parallel_reads=4)
    fake_agent.final_state = "ERR"
    with pytest.raises(RuntimeError, match="nixl transfer failed"):
        cuda_nixl.load_nixl_arraydict(_nixl_val((16,)))

    assert len(fake_agent.released_xfers) == 4
    assert len(mocked_cuda.calls["free"]) == 1


def test_agents_use_the_configured_workers_and_tcp_segments(monkeypatch):
    """The parallel-read agent gets one UCX worker per read, the other agents one.

    All use the configured TCP segment size, unless a UCX variable is already set.
    """
    from types import SimpleNamespace

    from tesseract_core.runtime import config

    backends = []

    class Agent:
        def __init__(self, name, conf):
            assert conf.backends == []

        def create_backend(self, name, params):
            backends.append((name, params))

    fake_api = SimpleNamespace(
        nixl_agent=Agent,
        nixl_agent_config=lambda **kwargs: SimpleNamespace(**kwargs),
        nixl_thread_sync_t=SimpleNamespace(NIXL_THREAD_SYNC_STRICT="strict"),
    )
    environ = {"UCX_TCP_RX_SEG_SIZE": "64k"}
    monkeypatch.setattr(cuda_nixl.os, "environ", environ)
    monkeypatch.setattr(cuda_nixl, "_EXPORT_AGENT", None)
    monkeypatch.setattr(cuda_nixl, "_READ_AGENT", None)
    monkeypatch.setattr(cuda_nixl, "_PARALLEL_READ_AGENT", None)
    monkeypatch.setattr(cuda_nixl, "_import_nixl_api", lambda: fake_api)
    config.update_config(nixl_parallel_reads=3, nixl_ucx_tcp_seg_size="2m")

    cuda_nixl._get_export_agent()
    cuda_nixl._get_read_agent()
    cuda_nixl._get_parallel_read_agent()

    assert backends == [
        ("UCX", {"num_workers": "1"}),
        ("UCX", {"num_workers": "1"}),
        ("UCX", {"num_workers": "3"}),
    ]
    assert environ == {"UCX_TCP_RX_SEG_SIZE": "64k", "UCX_TCP_TX_SEG_SIZE": "2m"}


def test_concurrent_reads_from_one_producer_take_turns(fake_agent):
    """A second read from a producer loads its metadata only after the first ends."""
    second_loaded = threading.Event()

    def second_read():
        with cuda_nixl._remote_agent(fake_agent, "producer", b"meta-2"):
            second_loaded.set()

    with cuda_nixl._remote_agent(fake_agent, "producer", b"meta-1"):
        thread = threading.Thread(target=second_read)
        thread.start()
        assert not second_loaded.wait(timeout=0.2)
        assert fake_agent.remote_agents == [b"meta-1"]
    thread.join(timeout=5)

    assert second_loaded.is_set()
    assert fake_agent.remote_agents == [b"meta-1", b"meta-2"]
    assert fake_agent.removed_agents == ["producer", "producer"]
    assert not cuda_nixl._PRODUCER_LOCKS


def test_metadata_must_describe_the_named_producer(fake_agent):
    with (
        pytest.raises(ValueError, match="describes 'producer'"),
        cuda_nixl._remote_agent(fake_agent, "someone-else", b"meta"),
    ):
        pass
    assert fake_agent.removed_agents == ["producer"]
    assert not cuda_nixl._PRODUCER_LOCKS


def test_missing_nixl_names_the_matching_build(monkeypatch):
    # No NIXL build exists for this CUDA runtime, so importing it fails as if
    # it were not installed.
    monkeypatch.setattr(cuda_nixl.cuda_api, "runtime_version", lambda: 99020)
    monkeypatch.setattr(
        cuda_nixl.cuda_api, "runtime_library_path", lambda: "/env/libcudart.so.99"
    )
    monkeypatch.setattr(cuda_nixl.ctypes, "CDLL", lambda *args, **kwargs: None)
    monkeypatch.delitem(sys.modules, "nixl._api", raising=False)
    monkeypatch.setattr(cuda_nixl, "_EXPORT_AGENT", None)

    with pytest.raises(RuntimeError) as exc_info:
        cuda_nixl._get_export_agent()
    message = str(exc_info.value)
    assert "CUDA 99.2" in message
    assert "/env/libcudart.so.99" in message
    assert "pip install nixl-cu99" in message
    assert "#install-nixl" in message
