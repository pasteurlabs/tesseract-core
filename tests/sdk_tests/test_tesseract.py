import builtins
import functools
import gc
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from textwrap import dedent
from unittest.mock import MagicMock, Mock

import meteorjson
import numpy as np
import pybase64
import pytest
import requests
from pydantic import ValidationError

from tesseract_core import Tesseract
from tesseract_core.sdk import engine
from tesseract_core.sdk.docker_client import Container
from tesseract_core.sdk.tesseract import (
    EncodingContext,
    HTTPClient,
    RequestedEncoding,
    _close_encoding_context,
    _decode_array,
    _encode_array,
    _encode_payload,
    _tree_map,
)
from tests.sdk_tests.conftest import build_venv

# Inputs for the dummy Tesseract, used by the from_source tests below.
SUBPROCESS_INPUTS = {
    "a": np.array([1.0, 2.0], dtype=np.float32),
    "b": np.array([3.0, 4.0], dtype=np.float32),
    "s": 2,
}


class FakeContainer(Container):
    """Stands in for a served container, without touching docker.

    A real `Container` subclass rather than a bare stub, so it satisfies both the
    `ServedTesseract` interface and the `Container` that `container_info` returns
    -- a member added to either without one here is an error, not a surprise in
    production.
    """

    host_ip = "127.0.0.1"
    host_port = "1234"

    def __init__(self):
        super().__init__(
            id="container-id-123",
            short_id="container-id",
            name="container-id-123",
            attrs={},
        )
        self.removals = []

    def reload(self) -> None:
        pass

    def is_running(self) -> bool:
        return True

    def remove(self, v: bool = False, link: bool = False, force: bool = False) -> None:
        self.removals.append(force)

    def logs(self) -> bytes:
        return b"fake container logs"


@pytest.fixture
def mock_serving(mocker):
    fake_container = FakeContainer()

    serve_mock = mocker.patch("tesseract_core.sdk.engine.serve")
    serve_mock.return_value = fake_container.id, fake_container

    return {
        "serve_mock": serve_mock,
        "container": fake_container,
    }


@pytest.fixture
def mock_clients(mocker):
    mocker.patch("tesseract_core.sdk.tesseract.HTTPClient.run_tesseract")
    mocker.patch(
        "tesseract_core.sdk.tesseract.HTTPClient.openapi_schema", {"paths": {}}
    )


def test_Tesseract_init_raises():
    # Direct instantiation is not allowed. Use one of the from_* constructors.
    with pytest.raises(TypeError, match="cannot be instantiated directly"):
        Tesseract(url="localhost")


def test_Tesseract_from_url():
    # Instantiate with a url
    t = Tesseract.from_url("localhost")

    # Using it as a context manager should be a no-op
    with t:
        pass


@pytest.mark.parametrize(
    "url, expected",
    [
        ("localhost", "http://localhost"),
        ("localhost:8000", "http://localhost:8000"),
        ("helloworld:8000/", "http://helloworld:8000"),
        ("127.0.0.1:8000", "http://127.0.0.1:8000"),
        ("https://example.com:8443/prefix/", "https://example.com:8443/prefix"),
    ],
)
def test_Tesseract_from_url_adds_missing_scheme(url, expected):
    assert Tesseract.from_url(url)._client.url == expected


@pytest.mark.parametrize("run_id", ["../escaped", "run.1"])
def test_Tesseract_from_tesseract_api_rejects_an_invalid_run_id(
    dummy_tesseract_module, tmp_path, run_id
):
    t = Tesseract.from_tesseract_api(
        dummy_tesseract_module, output_path=tmp_path / "out"
    )
    with pytest.raises(ValueError, match="Invalid run_id"):
        t.apply({}, run_id=run_id)
    assert not (tmp_path / "escaped").exists()


def test_Tesseract_from_tesseract_api(dummy_tesseract_location, dummy_tesseract_module):
    all_endpoints = {
        "apply",
        "jacobian",
        "jacobian_vector_product",
        "vector_jacobian_product",
        "health",
        "abstract_eval",
        "check_gradients",
        "test",
        "validate_apply",
        "validate_jacobian",
        "validate_jacobian_vector_product",
        "validate_vector_jacobian_product",
        "validate_abstract_eval",
    }

    t = Tesseract.from_tesseract_api(dummy_tesseract_location / "tesseract_api.py")
    endpoints = set(t.available_endpoints)
    assert endpoints == all_endpoints

    # should also work when importing the module, and as a context manager
    with Tesseract.from_tesseract_api(dummy_tesseract_module) as t:
        endpoints = set(t.available_endpoints)
    assert endpoints == all_endpoints


def test_Tesseract_from_tesseract_api_reports_invalid_inputs(dummy_tesseract_module):
    t = Tesseract.from_tesseract_api(dummy_tesseract_module)
    with pytest.raises(ValidationError) as excinfo:
        t.apply({"a": [1.0, 2.0], "c": "not an input"})

    errors = excinfo.value.errors()
    assert [(e["loc"], e["msg"]) for e in errors] == [
        (("inputs", "b"), "Missing required field"),
        (("inputs", "c"), "Unexpected field (expected one of: a, b, s, normalize)"),
    ]
    # As over HTTP, the message has no pydantic docs link and omits the rejected input
    assert "errors.pydantic.dev" not in str(excinfo.value)
    assert "not an input" not in str(excinfo.value)


# Loading the runtime package is slowed down so that from_tesseract_api starts
# while the first GPU call holds the package's import lock.
_FROM_TESSERACT_API_DURING_FIRST_GPU_CALL_CODE = dedent(
    """
    import importlib.machinery
    import sys
    import threading
    import time

    from tesseract_core import Tesseract
    from tesseract_core.sdk import tesseract as sdk

    assert "tesseract_core.runtime" not in sys.modules

    class SlowLoader(importlib.machinery.SourceFileLoader):
        def create_module(self, spec):
            # Runs under the package's import lock, before the package is in
            # sys.modules.
            time.sleep(0.2)

    class SlowRuntimeFinder:
        def find_spec(self, name, path=None, target=None):
            if name != "tesseract_core.runtime":
                return None
            spec = importlib.machinery.PathFinder.find_spec(name, path)
            spec.loader = SlowLoader(spec.loader.name, spec.loader.path)
            return spec

    sys.meta_path.insert(0, SlowRuntimeFinder())
    errors = []

    def first_gpu_call():
        try:
            sdk._import_cuda_arrays()
        except Exception as exc:
            errors.append(repr(exc))

    def create_tesseract():
        time.sleep(0.05)
        try:
            Tesseract.from_tesseract_api(sys.argv[1])
        except Exception as exc:
            errors.append(repr(exc))

    threads = [
        threading.Thread(target=first_gpu_call),
        threading.Thread(target=create_tesseract),
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors, errors
    """
)


def test_Tesseract_from_tesseract_api_during_a_first_gpu_call(
    dummy_tesseract_location,
):
    """Creating an in-process Tesseract doesn't deadlock with a first GPU call on another thread.

    The run needs a fresh interpreter, so that the runtime is not imported yet.
    """
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            _FROM_TESSERACT_API_DURING_FIRST_GPU_CALL_CODE,
            str(dummy_tesseract_location / "tesseract_api.py"),
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr[-2000:]


def test_Tesseract_from_tesseract_api_does_not_leak_config_between_instances(
    dummy_tesseract_module, tmp_path
):
    """Check that a second in-process Tesseract stays isolated from a prior one.

    Each instance's configuration must be independent, the same way it
    already is for from_image (#672). Construction must also leave the
    process-global config exactly as it found it, since a Tesseract's own
    config lives in its client's captured snapshot, not in global state.
    """
    from tesseract_core.runtime.config import snapshot_config

    outer_snapshot = snapshot_config()

    first_output = tmp_path / "first_output"
    first_output.mkdir()
    first = Tesseract.from_tesseract_api(
        dummy_tesseract_module,
        output_path=first_output,
        output_format="json",
    )
    first_config = first._client._config_snapshot[0]
    assert Path(first_config.output_path) == first_output
    assert first_config.output_format == "json"

    # A fresh instance that requests neither option must not see the first
    # instance's explicit overrides leaking into its runtime config.
    second = Tesseract.from_tesseract_api(dummy_tesseract_module)
    second_config = second._client._config_snapshot[0]
    assert Path(second_config.output_path) != first_output
    assert second_config.output_format == "json+base64"  # from_tesseract_api's default

    # Neither construction should have left a mark on the process-global
    # config that anything outside these two instances could observe.
    assert snapshot_config() == outer_snapshot


def test_Tesseract_apply_runs_under_its_own_config_after_a_later_instance_is_built(
    dummy_tesseract_module, tmp_path, mocker
):
    """A call on an earlier Tesseract runs under its own config, not the global one.

    Simulates a second instance's config being globally active (e.g. because
    it is mid-call) while the first instance's apply() runs. profiling is the
    config value run_tesseract() reads via get_config(), so it shows directly
    whether the wrong config leaks in.
    """
    from tesseract_core.runtime.config import override_config

    first_output = tmp_path / "first_output"
    first_output.mkdir()
    first = Tesseract.from_tesseract_api(
        dummy_tesseract_module,
        output_path=first_output,
        runtime_config={"profiling": True},
    )

    second = Tesseract.from_tesseract_api(dummy_tesseract_module)
    assert second._client._config_snapshot[0].profiling is False
    assert Path(second._client._config_snapshot[0].output_path) != first_output

    # While second's own snapshot is (hypothetically) the active global
    # config, e.g. because second.apply() is itself mid-call right now.
    with override_config(second._client._config_snapshot):
        profiler_spy = mocker.patch("tesseract_core.runtime.profiler.Profiler")
        result = first.apply({"a": [1.0, 2.0], "b": [0.0, 0.0], "s": 1})
        assert list(result["result"]) == [1.0, 2.0]

        # first's own profiling=True setting reached the Profiler, not the
        # profiling=False that's globally active for second's sake.
        assert profiler_spy.call_args.kwargs["enabled"] is True

        # The run went to first's own output dir, not second's.
        run_dirs = list(first_output.glob("run_*"))
        assert len(run_dirs) == 1


def test_Tesseract_config_edit_from_within_endpoint_persists_across_calls(
    dummy_tesseract_module, mocker
):
    """A config edit made inside an endpoint carries over to later calls.

    This mirrors the containerized case, where the runtime config is a live
    process global for the lifetime of the container.
    """
    from tesseract_core.runtime.config import get_config, update_config

    tess = Tesseract.from_tesseract_api(dummy_tesseract_module)
    assert tess._client._config_snapshot[0].profiling is False

    original_apply = tess._client._endpoints["apply"]

    @functools.wraps(original_apply)
    def apply_that_enables_profiling(payload):
        update_config(profiling=True)
        return original_apply(payload)

    tess._client._endpoints["apply"] = apply_that_enables_profiling

    tess.apply({"a": [1.0, 2.0], "b": [0.0, 0.0], "s": 1})
    assert tess._client._config_snapshot[0].profiling is True

    # A subsequent call runs under the edited config: the profiler is enabled.
    tess._client._endpoints["apply"] = original_apply
    profiler_spy = mocker.patch("tesseract_core.runtime.profiler.Profiler")
    tess.apply({"a": [1.0, 2.0], "b": [0.0, 0.0], "s": 1})
    assert profiler_spy.call_args.kwargs["enabled"] is True

    # The edit stayed contained to this instance's snapshot, not the global.
    assert get_config().profiling is False


def test_Tesseract_from_tesseract_api_resolves_paths_against_own_config(
    tmp_path, monkeypatch
):
    """InputPath / OutputPath resolve against the instance's paths, not the cwd (#880)."""
    api_file = tmp_path / "tesseract_api.py"
    api_file.write_text(
        dedent(
            """
            from pathlib import Path

            from pydantic import BaseModel
            from tesseract_core.runtime.config import get_config
            from tesseract_core.runtime.experimental import InputPath, OutputPath

            class InputSchema(BaseModel):
                data: InputPath

            class OutputSchema(BaseModel):
                copied: OutputPath

            def apply(inputs: InputSchema) -> OutputSchema:
                outfile = Path(get_config().output_path) / "copied.txt"
                outfile.write_text(inputs.data.read_text())
                return OutputSchema(copied=outfile)
            """
        )
    )

    input_dir = tmp_path / "inputs"
    input_dir.mkdir()
    (input_dir / "data.txt").write_text("right")
    output_dir = tmp_path / "outputs"
    output_dir.mkdir()

    # A same-named decoy in the cwd must not be picked up.
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    (cwd / "data.txt").write_text("wrong")
    monkeypatch.chdir(cwd)

    tess = Tesseract.from_tesseract_api(
        api_file, input_path=input_dir, output_path=output_dir
    )
    result = tess.apply({"data": "data.txt"})
    # OutputPath is returned relative to output_path, as from a container.
    assert result["copied"] == "copied.txt"
    assert (output_dir / "copied.txt").read_text() == "right"


def test_rejects_imported_module(dummy_tesseract_module):
    """A module cannot be handed to another process, so say so clearly.

    Tested against the helper rather than `from_source`, whose annotation lets
    typeguard reject it first under the test suite -- but nothing enforces
    annotations at runtime, so the check still has to exist.
    """
    from tesseract_core.sdk.tesseract import _subprocess_spawn_config

    with pytest.raises(ValueError, match="already imported module was given"):
        _subprocess_spawn_config(
            dummy_tesseract_module,
            input_path=None,
            output_path=None,
            output_format="json+base64",
            gpu_transport=None,
            runtime_config=None,
            python_executable=None,
            startup_timeout=1.0,
        )


def test_Tesseract_from_image(mock_serving, mock_clients):
    # Object is built and has the correct attributes set
    t = Tesseract.from_image(
        "sometesseract:0.2.3", input_path="/my/files", gpus=["all"]
    )

    # Now we can use it as a context manager
    # NOTE: we invoke available_endpoints because it requires an active client and is not cached
    with t:
        _ = t.available_endpoints

    # Trying to use methods from outside the context manager should raise
    with pytest.raises(RuntimeError):
        _ = t.available_endpoints

    # Works if we serve first
    try:
        t.serve()
        _ = t.available_endpoints
    finally:
        t.teardown()


def test_container_info_returns_container_during_serve(mock_serving, mock_clients):
    """``container_info()`` returns the container being served.

    Each call delegates to ``Containers.get(container_name)``, so we
    patch that lookup and verify the call site forwards the running
    container's name through unchanged. Outside the serve window the
    call must raise.
    """
    t = Tesseract.from_image("sometesseract:0.2.3")

    # Pre-serve: not yet running, so the call raises.
    with pytest.raises(RuntimeError, match="only available for served Tesseracts"):
        t.container_info()

    with t:
        # The container we are already holding, rather than a fresh lookup
        assert t.container_info() is mock_serving["container"]

    # Post-teardown: container is gone, so the call raises again.
    with pytest.raises(RuntimeError, match="only available for served Tesseracts"):
        t.container_info()


def test_container_info_raises_for_non_image_tesseract():
    """Tesseracts created via from_url have no Docker container backing them."""
    t = Tesseract.from_url("http://localhost:1234")
    with pytest.raises(
        RuntimeError, match=r"only available when using `Tesseract\.from_image"
    ):
        t.container_info()


def test_container_info_unavailable(dummy_api_path):
    tess = Tesseract.from_source(dummy_api_path, python_executable=sys.executable)
    with pytest.raises(RuntimeError, match="from_image"):
        tess.container_info()


def test_del_tesseract_triggers_teardown(mock_serving):
    """Deleting a served Tesseract must tear down its container via weakref.finalize."""
    import gc

    container = mock_serving["container"]
    t = Tesseract.from_image("sometesseract:0.2.3")
    t.serve()
    assert container.removals == []

    del t
    gc.collect()
    assert container.removals == [True]


def test_garbage_collection_reaps_process(dummy_api_path):
    """A forgotten Tesseract must not leave an orphaned process behind."""
    import gc

    tess = Tesseract.from_source(dummy_api_path, python_executable=sys.executable)
    tess.serve()
    # Hold the process, not the Tesseract, so it can still be collected.
    process = tess._serve_context.process

    del tess
    gc.collect()

    assert process.poll() is not None


def test_del_tesseract_purges_auto_tempdir(mock_serving):
    """The auto-created output tempdir is removed when the Tesseract is collected."""
    import gc

    t = Tesseract.from_image("sometesseract:0.2.3")
    output_path = t._spawn_config["output_path"]
    assert output_path.is_dir()

    del t
    gc.collect()
    assert not output_path.exists()


def test_auto_created_scratch_dirs_are_purged(dummy_api_path):
    """What we made, we clean up -- unlike directories the caller passed in."""
    tess = Tesseract.from_source(
        dummy_api_path, python_executable=sys.executable, output_format="json+binref"
    )
    scratch = [
        Path(tess._spawn_config["input_path"]),
        Path(tess._spawn_config["output_path"]),
    ]
    assert all(d.exists() for d in scratch)

    with tess:
        tess.apply(SUBPROCESS_INPUTS)
    del tess
    gc.collect()

    assert not any(d.exists() for d in scratch)


def test_user_output_path_is_not_purged(mock_serving, tmp_path):
    """A user-supplied output path must survive garbage collection of the Tesseract."""
    import gc

    t = Tesseract.from_image("sometesseract:0.2.3", output_path=tmp_path)
    assert t._spawn_config["output_path"] == tmp_path.resolve()

    del t
    gc.collect()
    assert tmp_path.is_dir()


def test_given_scratch_dirs_are_left_alone(dummy_api_path, tmp_path):
    given_in, given_out = tmp_path / "in", tmp_path / "out"
    given_in.mkdir()
    given_out.mkdir()

    tess = Tesseract.from_source(
        dummy_api_path,
        python_executable=sys.executable,
        input_path=given_in,
        output_path=given_out,
        output_format="json+binref",
    )
    with tess:
        tess.apply(SUBPROCESS_INPUTS)
    del tess
    gc.collect()

    assert given_in.exists() and given_out.exists()


def test_tesseract_in_foreign_environment(dummy_api_path, tmp_path):
    """A Tesseract runs under an interpreter the caller could not have used."""
    ours = f"{sys.version_info.major}.{sys.version_info.minor}"
    foreign = next(v for v in ("3.12", "3.11", "3.13") if v != ours)

    env = os.environ.copy()
    # An earlier in-process import may have put our sys.path on PYTHONPATH,
    # which a different interpreter would inherit and pick our packages from.
    env.pop("PYTHONPATH", None)

    with tempfile.TemporaryDirectory(dir=tmp_path) as venv_dir:
        interpreter = build_venv(Path(venv_dir) / "env", python=foreign)

        reported = subprocess.run(
            [
                str(interpreter),
                "-c",
                "import sys; print('%d.%d' % sys.version_info[:2])",
            ],
            check=True,
            capture_output=True,
            text=True,
            env=env,
        ).stdout.strip()

        # Guard the premise: same interpreter would prove nothing
        assert reported == foreign
        assert reported != ours

        # Inside the temporary directory: the Tesseract runs on that
        # interpreter, so it has to outlive neither more nor less than this.
        with Tesseract.from_source(
            dummy_api_path, python_executable=interpreter
        ) as tess:
            result = tess.apply(SUBPROCESS_INPUTS)

    np.testing.assert_allclose(result["result"], [5.0, 8.0])


def test_Tesseract_schema_method(mocker, mock_serving):
    schema = {"#defs": {"some": "stuff"}}
    mocker.patch("tesseract_core.sdk.tesseract.HTTPClient.openapi_schema", schema)

    with Tesseract.from_image("sometesseract:0.2.3") as t:
        openapi_schema = t.openapi_schema

    assert openapi_schema == schema


def test_serve_lifecycle(mock_serving, mock_clients):
    t = Tesseract.from_image("sometesseract:0.2.3")

    with t:
        pass

    mock_serving["serve_mock"].assert_called_once()
    call_kwargs = mock_serving["serve_mock"].call_args.kwargs

    expected_kwargs = {
        "image_name": "sometesseract:0.2.3",
        "port": None,
        "volumes": [],
        "environment": {},
        "gpus": None,
        "debug": True,
        "num_workers": 1,
        "network": None,
        "network_alias": None,
        "host_ip": "127.0.0.1",
        "user": None,
        "memory": None,
        "input_path": None,
        "output_format": "json+base64",
        # Unset by the caller: forwarded as None so serve() defers to
        # runtime_config, falling back to "none" when neither sets it.
        "gpu_transport": None,
        "docker_args": None,
        "runtime_config": None,
        "skip_health_check": False,
        "startup_timeout": engine.DEFAULT_STARTUP_TIMEOUT,
    }

    for key, expected_value in expected_kwargs.items():
        assert call_kwargs[key] == expected_value, f"Mismatch for {key!r}"

    # Output_path is auto-created as a temp directory
    assert call_kwargs["output_path"].is_dir()
    # Check that no unexpected kwargs were passed
    assert call_kwargs.keys() == expected_kwargs.keys() | {"output_path"}

    assert mock_serving["container"].removals == [True]

    # check that the same Tesseract obj cannot be used to instantiate two containers
    with pytest.raises(RuntimeError), t, t:
        pass


@pytest.mark.parametrize(
    ("encoding", "expected"),
    [
        ({}, None),
        ({"output_format": "json+base64"}, "application/json+base64"),
        # Opting out is sent too, since runtimes 1.13 and 1.14 otherwise fall
        # back to the transport they were configured with
        ({"gpu_transport": "none"}, "application/*; gpu_transport=none"),
        ({"gpu_transport": "cuda_ipc"}, "application/*; gpu_transport=cuda_ipc"),
        (
            {"output_format": "json", "compression": "none"},
            "application/json; compression=none",
        ),
    ],
)
def test_accept_header(encoding, expected):
    from tesseract_core.sdk.tesseract import RequestedEncoding

    assert RequestedEncoding(**encoding).accept_header() == expected


# What runtimes of each age advertise in their OpenAPI schema
_SCHEMA_BEFORE_1_13 = {}
_SCHEMA_1_13 = {"x-supported-output-formats": ["json", "json+base64", "json+binref"]}
_SCHEMA_CURRENT = {
    **_SCHEMA_1_13,
    "x-supported-gpu-transports": ["none"],
    "x-supported-compressions": ["none", "lz4"],
}


@pytest.mark.parametrize(
    ("schema", "encoding", "expected"),
    [
        # Runtimes before 1.13 cannot parse parameters, but never pass GPU arrays
        # by reference, so opting out needs no parameter
        (
            _SCHEMA_BEFORE_1_13,
            {"output_format": "json+base64", "gpu_transport": "none"},
            "application/json+base64",
        ),
        (_SCHEMA_BEFORE_1_13, {"gpu_transport": "cuda_ipc"}, ValueError),
        (_SCHEMA_BEFORE_1_13, {"compression": "lz4"}, ValueError),
        # Runtimes 1.13 and 1.14 parse parameters without advertising which
        # values they accept, so the server gets the final say. GPU transports
        # are the exception, because these runtimes name GPUs in an older format
        (
            _SCHEMA_1_13,
            {"gpu_transport": "none"},
            "application/*; gpu_transport=none",
        ),
        (_SCHEMA_1_13, {"gpu_transport": "cuda_ipc"}, ValueError),
        (_SCHEMA_1_13, {"output_format": "msgpack"}, ValueError),
        (_SCHEMA_CURRENT, {"gpu_transport": "cuda_ipc"}, ValueError),
        (
            _SCHEMA_CURRENT,
            {"compression": "lz4"},
            "application/*; compression=lz4",
        ),
    ],
)
def test_encoding_is_fit_to_what_the_server_advertises(schema, encoding, expected):
    from tesseract_core.sdk.tesseract import (
        RequestedEncoding,
        ServerCapabilities,
        _fit_encoding_to_server,
    )

    capabilities = ServerCapabilities.from_openapi_schema(schema)
    requested = RequestedEncoding(**encoding)
    if expected is ValueError:
        with pytest.raises(ValueError):
            _fit_encoding_to_server(requested, capabilities)
    else:
        fitted = _fit_encoding_to_server(requested, capabilities)
        assert fitted.accept_header() == expected


@pytest.mark.parametrize(
    ("schema", "expected"),
    [
        (_SCHEMA_BEFORE_1_13, None),
        (_SCHEMA_1_13, "application/*; gpu_transport=none"),
        (_SCHEMA_CURRENT, "application/*; gpu_transport=none"),
    ],
)
def test_calls_request_no_gpu_transport_unless_asked(mocker, schema, expected):
    # Runtimes 1.13 and 1.14 use the GPU transport they serve unless a request
    # names one, so calls that do not ask for a transport request "none"
    from tesseract_core.sdk.tesseract import ServerCapabilities

    tess = Tesseract.from_url("localhost")
    tess._client.server_capabilities = ServerCapabilities.from_openapi_schema(schema)
    response = mocker.Mock(ok=True, status_code=200, content=b"{}", headers={})
    request = mocker.patch.object(
        tess._client._session, "request", return_value=response
    )

    tess.apply({})

    headers = request.call_args.kwargs.get("headers") or {}
    assert headers.get("Accept") == expected


def test_compression_warns_when_the_server_may_ignore_it():
    from tesseract_core.sdk.tesseract import ServerCapabilities

    tess = Tesseract.from_url("localhost")
    tess._client.server_capabilities = ServerCapabilities.from_openapi_schema(
        _SCHEMA_1_13
    )
    with pytest.warns(UserWarning, match="ignore the requested compression") as record:
        tess.with_encoding(compression="lz4")

    # Points at the with_encoding call, not into the SDK
    assert [w.filename for w in record] == [__file__]


def test_in_process_tesseracts_have_no_server_capabilities(dummy_tesseract_module):
    # In-process Tesseracts share memory with the caller, so there is nothing to
    # transport -- even when a GPU transport is configured.
    local = Tesseract.from_tesseract_api(
        dummy_tesseract_module, gpu_transport="cuda_ipc"
    )
    assert local.server_capabilities is None


def test_in_process_gpu_transport_is_the_one_it_was_created_with(
    dummy_tesseract_module,
):
    # Integrations hand an in-process Tesseract GPU arrays as they are only if it
    # was created to accept them, since only its creator knows whether the
    # endpoints can handle them.
    default = Tesseract.from_tesseract_api(dummy_tesseract_module)
    assert default.resolve_gpu_transport() == "none"
    with pytest.raises(ValueError, match="does not accept gpu_transport='cuda_ipc'"):
        default.with_encoding(gpu_transport="cuda_ipc")

    enabled = Tesseract.from_tesseract_api(
        dummy_tesseract_module, gpu_transport="cuda_ipc"
    )
    assert enabled.resolve_gpu_transport() == "cuda_ipc"
    assert enabled.current_encoding.gpu_transport == "cuda_ipc"
    disabled = enabled.with_encoding(gpu_transport="none")
    assert disabled.resolve_gpu_transport() == "none"
    assert disabled.current_encoding.gpu_transport == "none"


def test_HTTPClient_only_decodes_what_the_server_marks_as_an_array(mocker):
    """An output that has a "shape" of its own is not an encoded array."""
    mock_response = mocker.Mock()
    mock_response.content = meteorjson.dumps(
        {
            "grid": {"shape": [2, 3], "spacing": 0.5},
            "values": {
                "object_type": "array",
                "shape": [2],
                "dtype": "float32",
                "data": {"buffer": [1.0, 2.0], "encoding": "json"},
            },
        }
    )
    mock_response.ok = True
    mock_response.status_code = 200
    mocker.patch("requests.Session.request", return_value=mock_response)

    out = HTTPClient("somehost").run_tesseract("apply", {"inputs": {}})

    assert out["grid"] == {"shape": [2, 3], "spacing": 0.5}
    np.testing.assert_array_equal(
        out["values"], np.array([1.0, 2.0], dtype="float32"), strict=True
    )


@pytest.mark.parametrize(
    "run_id",
    [None, "fizzbuzz"],
)
def test_HTTPClient_run_tesseract(mocker, run_id):
    mock_response = mocker.Mock()
    mock_response.content = b'{"result": [4, 4, 4]}'
    mock_response.ok = True
    mock_response.status_code = 200

    mocked_request = mocker.patch(
        "requests.Session.request",
        return_value=mock_response,
    )

    client = HTTPClient("somehost")

    out = client.run_tesseract("apply", {"inputs": {"a": 1}}, run_id=run_id)

    assert out == {"result": [4, 4, 4]}
    expected_params = {} if run_id is None else {"run_id": run_id}
    # timeout is omitted (not passed as None) so that passing the session to a
    # starlette TestClient does not trigger a StarletteDeprecationWarning.
    mocked_request.assert_called_with(
        method="POST",
        url="http://somehost/apply",
        data=meteorjson.dumps({"inputs": {"a": 1}}),
        params=expected_params,
    )


def test_HTTPClient_timeout_passed_to_request(mocker):
    """HTTPClient passes its timeout to every requests.Session.request call."""
    mock_response = mocker.Mock()
    mock_response.content = b'{"status": "ok"}'
    mock_response.ok = True
    mock_response.status_code = 200

    mocked_request = mocker.patch(
        "requests.Session.request",
        return_value=mock_response,
    )

    client = HTTPClient("somehost", timeout=42)
    client.run_tesseract("health")

    mocked_request.assert_called_with(
        method="GET",
        url="http://somehost/health",
        data=b"null",
        params={},
        timeout=42,
    )


def test_HTTPClient_default_timeout(mocker):
    """HTTPClient has no timeout by default."""
    mock_response = mocker.Mock()
    mock_response.content = b'{"status": "ok"}'
    mock_response.ok = True
    mock_response.status_code = 200

    mocked_request = mocker.patch(
        "requests.Session.request",
        return_value=mock_response,
    )

    client = HTTPClient("somehost")
    client.run_tesseract("health")

    # The timeout kwarg is omitted entirely when unset (equivalent to None for
    # requests) to avoid a StarletteDeprecationWarning with a TestClient session.
    assert "timeout" not in mocked_request.call_args.kwargs


def test_HTTPClient_timeout_tuple(mocker):
    """HTTPClient accepts a (connect, read) timeout tuple."""
    mock_response = mocker.Mock()
    mock_response.content = b'{"status": "ok"}'
    mock_response.ok = True
    mock_response.status_code = 200

    mocked_request = mocker.patch(
        "requests.Session.request",
        return_value=mock_response,
    )

    client = HTTPClient("somehost", timeout=(5, 300))
    client.run_tesseract("health")

    assert mocked_request.call_args.kwargs["timeout"] == (5, 300)


def test_HTTPClient_run_tesseract_raises_validation_error(mocker):
    error_detail = {
        "detail": [
            {
                "type": "missing",
                "loc": ["body", "inputs", "a"],
                "msg": "Field required",
                "input": {"whoops": "whatever"},
            },
            {
                "type": "missing",
                "loc": ["body", "inputs", "b"],
                "msg": "Field required",
                "input": {"whoops": "whatever"},
            },
            {
                "type": "extra_forbidden",
                "loc": ["body", "inputs", "whoops"],
                "msg": "Extra inputs are not permitted",
                "input": "whatever",
            },
            {
                "type": "value_error",
                "loc": ["body", "inputs", "bar"],
                "msg": "Value error, Dimensionality mismatch: 2D array cannot be cast to 1D",
                "input": [[1.0, 2.0], [2.0, 3.0], [3.0, 4.0]],
                "error": {},
            },
        ]
    }
    mock_response = mocker.Mock()
    mock_response.content = meteorjson.dumps(error_detail)
    mock_response.status_code = 422

    mocker.patch(
        "requests.Session.request",
        return_value=mock_response,
    )

    client = HTTPClient("somehost")

    with pytest.raises(ValidationError) as excinfo:
        client.run_tesseract("apply", {"inputs": {"whoops": "whatever"}})

    # This checks as well that no duplicate "Value error" is in msg
    assert (
        excinfo.value.errors()[3]["msg"]
        == "Value error, Dimensionality mismatch: 2D array cannot be cast to 1D"
    )


@pytest.mark.parametrize(
    "encoding, expected_data",
    [
        ("base64", {"buffer": "AACAPwAAAEAAAEBA", "encoding": "base64"}),
        ("raw", {"buffer": [1.0, 2.0, 3.0], "encoding": "raw"}),
    ],
)
def test_encode_array(encoding, expected_data):
    a = np.array([1.0, 2.0, 3.0], dtype="float32")

    encoded = _encode_array(a, encoding=encoding)

    assert encoded["shape"] == (3,)
    assert encoded["dtype"] == "float32"
    assert encoded["data"] == expected_data


def test_encode_array_binref(tmp_path):
    """_encode_array with encoding='binref' writes file and decodes properly."""
    a = np.array([1.0, 2.0, 3.0], dtype="float32")
    ctx = EncodingContext(input_dir=tmp_path)
    encoded = _encode_array(a, encoding="binref", ctx=ctx)

    assert encoded["shape"] == (3,)
    assert encoded["dtype"] == "float32"
    assert encoded["data"]["encoding"] == "binref"
    assert len(ctx.written_files) == 1
    assert ctx.written_files[0].exists()
    assert encoded["data"]["buffer"].endswith(":0")

    decoded = _decode_array(encoded, output_path=tmp_path)
    np.testing.assert_array_equal(decoded, a, strict=True)
    _close_encoding_context(ctx)
    assert not ctx.written_files


def test_encode_array_binref_missing_context_raises():
    """_encode_array with encoding='binref' without ctx raises ValueError."""
    a = np.array([1.0, 2.0, 3.0], dtype="float32")
    with pytest.raises(
        ValueError, match="EncodingContext is required when encoding is 'binref'"
    ):
        _encode_array(a, encoding="binref")


def test_encode_array_binref_missing_input_dir_raises():
    """_encode_array with encoding='binref' without input_dir or pool raises ValueError."""
    a = np.array([1.0, 2.0, 3.0], dtype="float32")
    ctx = EncodingContext()
    with pytest.raises(
        ValueError, match=r"EncodingContext\.input_dir or binref_pool is required"
    ):
        _encode_array(a, encoding="binref", ctx=ctx)


@pytest.mark.parametrize(
    "encoded, expected",
    [
        (
            {
                "shape": (3,),
                "dtype": "float32",
                "data": {"buffer": [1.0, 2.0, 3.0], "encoding": "raw"},
            },
            np.array([1.0, 2.0, 3.0], dtype="float32"),
        ),
        (
            {
                "shape": (1, 3),
                "dtype": "float32",
                "data": {"buffer": "AACAPwAAAEAAAEBA", "encoding": "base64"},
            },
            np.array([[1.0, 2.0, 3.0]], dtype="float32"),
        ),
    ],
)
def test_decode_array(encoded, expected):
    decoded = _decode_array(encoded)
    np.testing.assert_array_equal(decoded, expected, strict=True)


@pytest.mark.parametrize(
    "dtype",
    ["float32", "float64", "int32", "int64", "bool"],
)
def test_decode_array_various_dtypes(dtype):
    """Test that _decode_array handles various dtypes correctly with base64 encoding."""
    # Create test array with appropriate values for each dtype
    if dtype == "bool":
        original = np.array([True, False, True], dtype=dtype)
    else:
        original = np.array([1, 2, 3], dtype=dtype)

    # Encode using _encode_array with base64
    encoded = _encode_array(original, encoding="base64")

    # Decode back
    decoded = _decode_array(encoded)

    # Verify equivalence
    np.testing.assert_array_equal(decoded, original, strict=True)
    assert decoded.dtype == original.dtype


def test_encode_array_non_native_byte_order():
    original = np.array([1.0, 2.0, 3.0], dtype=">f8")
    decoded = _decode_array(_encode_array(original, encoding="base64"))
    np.testing.assert_array_equal(decoded, original)


@pytest.mark.parametrize("encoding", ["binref", "base64"])
def test_decode_array_lz4(encoding, tmp_path):
    from tesseract_core.runtime.array_encoding import _compress

    arr = np.array([1.0, 2.0, 3.0], dtype="float32")
    blob = _compress(arr.tobytes(), "lz4")

    if encoding == "binref":
        bin_file = tmp_path / "data.bin"
        bin_file.write_bytes(blob)
        buffer = f"data.bin:0:{len(blob)}"
        output_path = tmp_path
    else:
        buffer = pybase64.b64encode_as_string(blob)
        output_path = None

    encoded = {
        "shape": (3,),
        "dtype": "float32",
        "data": {"buffer": buffer, "encoding": encoding, "compression": "lz4"},
    }
    decoded = _decode_array(encoded, output_path=output_path)
    np.testing.assert_array_equal(decoded, arr, strict=True)


def _binref_encoded(bufferpath):
    """Build a json+binref encoded-array dict pointing at ``bufferpath``."""
    return {
        "shape": (2,),
        "dtype": "float64",
        "data": {"buffer": f"{bufferpath}:0", "encoding": "binref"},
    }


def test_decode_array_binref_rejects_path_escape(tmp_path):
    """A binref reference from the server must not escape output_path.

    Each vector below is a distinct way to try to break out of output_path,
    including absolute paths, ``..`` traversal, a prefix-sibling directory, and
    symlinks pointing outside.
    """
    output_path = tmp_path / "output_dir"
    output_path.mkdir()

    # Secrets living outside the sandbox.
    secret = tmp_path / "secret.bin"
    secret.write_bytes(b"\x00" * 16)
    outside_dir = tmp_path / "etc"
    outside_dir.mkdir()
    (outside_dir / "passwd").write_bytes(b"\x00" * 16)

    # A sibling dir whose name shares output_dir's prefix -- a naive
    # ``str.startswith`` containment check would wrongly allow this.
    sibling = tmp_path / "output_dir_evil"
    sibling.mkdir()
    (sibling / "x.bin").write_bytes(b"\x00" * 16)

    # Symlinks that live inside the sandbox but point outside it. resolve()
    # must follow them so the guard sees the real out-of-sandbox target.
    os.symlink(outside_dir, output_path / "link_to_dir")
    os.symlink(secret, output_path / "link_to_file")

    escape_vectors = [
        str(secret),  # absolute path
        str(outside_dir / "passwd"),  # absolute, /etc/passwd style
        "../secret.bin",  # single ..
        "../../../../../../etc/passwd",  # deep ..
        "subdir/../../secret.bin",  # .. that nets outside
        "..",  # parent of the sandbox
        "../output_dir_evil/x.bin",  # prefix-sibling trick
        "link_to_dir/passwd",  # traverse a symlinked dir to outside
        "link_to_file",  # a symlink file pointing outside
    ]

    for bufferpath in escape_vectors:
        encoded = _binref_encoded(bufferpath)
        with pytest.raises(ValueError, match="escapes output_path"):
            _decode_array(encoded, output_path=output_path)


def test_decode_array_binref_rejects_short_buffer(tmp_path):
    """A buffer too short for the declared array must not be padded with garbage."""
    (tmp_path / "data.bin").write_bytes(np.zeros(2, dtype="float64").tobytes())
    encoded = _binref_encoded("data.bin")
    encoded["shape"] = (4,)
    with pytest.raises(ValueError, match="too small"):
        _decode_array(encoded, output_path=tmp_path)


def test_decode_array_binref_rejects_missing_output_path():
    """A json+binref response cannot be decoded without a sandbox to confine it."""
    encoded = _binref_encoded("/etc/passwd")
    with pytest.raises(ValueError, match="output_path must be set"):
        _decode_array(encoded, output_path=None)


def test_decode_array_binref_allows_legitimate_paths(tmp_path):
    """Containment must not break legitimate in-directory reads.

    A ``..`` that resolves back inside output_path, and an output_path reached
    via a symlink, are both safe and must still decode.
    """
    real_output = tmp_path / "real_output"
    real_output.mkdir()
    payload = np.array([1.0, 2.0], dtype="float64")
    (real_output / "data.bin").write_bytes(payload.tobytes())

    # Plain in-sandbox read.
    decoded = _decode_array(_binref_encoded("data.bin"), output_path=real_output)
    np.testing.assert_array_equal(decoded, payload, strict=True)

    # A .. that resolves back inside the sandbox.
    decoded = _decode_array(_binref_encoded("sub/../data.bin"), output_path=real_output)
    np.testing.assert_array_equal(decoded, payload, strict=True)

    # output_path itself reached via a symlink must still work.
    linked_output = tmp_path / "linked_output"
    os.symlink(real_output, linked_output)
    decoded = _decode_array(_binref_encoded("data.bin"), output_path=linked_output)
    np.testing.assert_array_equal(decoded, payload, strict=True)


def test_binref_pool_checkout_reuses_slot(tmp_path):
    from tesseract_core.sdk.binref import BinrefWritePool

    pool = BinrefWritePool(tmp_path, max_slots=4)
    try:
        arr = np.array([1.0, 2.0, 3.0], dtype="float64")
        slot = pool.checkout(arr.nbytes)
        assert slot is not None
        assert slot.path.exists()
        pool.checkin(slot)

        # Checking out the same size again should reuse the same slot, not
        # allocate a new one.
        slot2 = pool.checkout(arr.nbytes)
        assert slot2 is slot
    finally:
        pool.close()


def test_binref_pool_grows_slot_for_larger_array(tmp_path):
    from tesseract_core.sdk.binref import BinrefWritePool

    pool = BinrefWritePool(tmp_path, max_slots=4)
    try:
        small = np.array([1.0, 2.0], dtype="float64")
        slot = pool.checkout(small.nbytes)
        original_capacity = slot.capacity
        pool.checkin(slot)

        big = np.zeros(10_000, dtype="float64")
        slot2 = pool.checkout(big.nbytes)
        assert slot2 is slot
        # Growth happens lazily in write(), not in checkout() itself.
        slot2.write(memoryview(big))
        assert slot2.capacity >= big.nbytes
        assert slot2.capacity > original_capacity
    finally:
        pool.close()


def test_binref_pool_falls_back_when_slots_exhausted(tmp_path):
    from tesseract_core.sdk.binref import BinrefWritePool

    pool = BinrefWritePool(tmp_path, max_slots=2)
    try:
        arr = np.array([1.0, 2.0], dtype="float64")
        slot_a = pool.checkout(arr.nbytes)
        slot_b = pool.checkout(arr.nbytes)
        assert slot_a is not None
        assert slot_b is not None

        # Both slots are checked out (never returned), so a third checkout
        # must signal fallback rather than exceeding max_slots.
        assert pool.checkout(arr.nbytes) is None

        pool.checkin(slot_a)
        # Now that a slot was returned, a checkout should succeed again.
        assert pool.checkout(arr.nbytes) is slot_a
    finally:
        pool.close()


def test_binref_pool_falls_back_when_over_byte_cap(tmp_path):
    from tesseract_core.sdk.binref import BinrefWritePool

    small = np.array([1.0, 2.0], dtype="float64")
    pool = BinrefWritePool(tmp_path, max_slots=4, max_bytes=small.nbytes)
    try:
        slot = pool.checkout(small.nbytes)
        assert slot is not None
        pool.checkin(slot)

        # A request that would exceed max_bytes by growing the existing slot
        # must fall back, not silently exceed the cap.
        big = np.zeros(10_000, dtype="float64")
        assert pool.checkout(big.nbytes) is None
    finally:
        pool.close()


def test_binref_pool_close_removes_slot_files(tmp_path):
    from tesseract_core.sdk.binref import BinrefWritePool

    pool = BinrefWritePool(tmp_path, max_slots=4)
    arr = np.array([1.0, 2.0], dtype="float64")
    slot = pool.checkout(arr.nbytes)
    assert slot.path.exists()

    pool.close()
    assert not slot.path.exists()


def testencode_array_binref_pooled_writes_and_decodes_correctly(tmp_path):
    from tesseract_core.sdk.binref import (
        BinrefWritePool,
        encode_array_binref_pooled,
    )

    pool = BinrefWritePool(tmp_path, max_slots=4)
    try:
        arr = np.array([1.0, 2.0, 3.0], dtype="float64")
        checked_out = []
        written_files = []
        encoded = encode_array_binref_pooled(arr, pool, checked_out, written_files)

        assert encoded["data"]["encoding"] == "binref"
        assert len(checked_out) == 1
        # A pool hit must not fall back to a plain written file.
        assert written_files == []

        decoded = _decode_array(encoded, output_path=tmp_path)
        np.testing.assert_array_equal(decoded, arr, strict=True)
    finally:
        pool.close()


@pytest.mark.parametrize("lazy", [False, True])
def testencode_array_binref_pooled_handles_empty_array(tmp_path, lazy):
    """An empty array carries no payload and must not be routed through a slot.

    A zero-length buffer cannot be memory-mapped, so the pool encode must fall
    back to a plain (empty) file rather than checking out a warm slot, and both
    the eager and lazy (mmap) decode paths must return an empty array.
    """
    from tesseract_core.sdk.binref import (
        BinrefWritePool,
        encode_array_binref_pooled,
    )

    pool = BinrefWritePool(tmp_path, max_slots=4)
    try:
        arr = np.array([], dtype="float64")
        checked_out = []
        written_files = []
        encoded = encode_array_binref_pooled(arr, pool, checked_out, written_files)

        assert encoded["shape"] == (0,)
        # No warm slot: an empty buffer goes through the plain file writer.
        assert checked_out == []
        assert len(written_files) == 1

        decoded = _decode_array(encoded, output_path=tmp_path, lazy=lazy)
        np.testing.assert_array_equal(decoded, arr, strict=True)
    finally:
        pool.close()
        for f in written_files:
            f.unlink(missing_ok=True)


def testencode_array_binref_pooled_falls_back_and_decodes_correctly(tmp_path):
    from tesseract_core.sdk.binref import (
        BinrefWritePool,
        encode_array_binref_pooled,
    )

    pool = BinrefWritePool(tmp_path, max_slots=1)
    try:
        arr_a = np.array([1.0, 2.0], dtype="float64")
        arr_b = np.array([3.0, 4.0, 5.0], dtype="float64")
        checked_out = []
        written_files = []

        encoded_a = encode_array_binref_pooled(arr_a, pool, checked_out, written_files)
        # Pool is now exhausted (max_slots=1, slot not checked in yet), so the
        # second encode must fall back to a plain file write.
        encoded_b = encode_array_binref_pooled(arr_b, pool, checked_out, written_files)

        assert len(checked_out) == 1
        assert len(written_files) == 1

        decoded_a = _decode_array(encoded_a, output_path=tmp_path)
        decoded_b = _decode_array(encoded_b, output_path=tmp_path)
        np.testing.assert_array_equal(decoded_a, arr_a, strict=True)
        np.testing.assert_array_equal(decoded_b, arr_b, strict=True)
    finally:
        pool.close()
        for f in written_files:
            f.unlink(missing_ok=True)


def test_binref_pool_lazy_decode_is_readonly_view(tmp_path):
    from tesseract_core.sdk.binref import (
        BinrefWritePool,
        encode_array_binref_pooled,
    )

    if os.name != "posix":
        pytest.skip("the pool and its mmap decode are POSIX-only")

    pool = BinrefWritePool(tmp_path, max_slots=4)
    try:
        arr = np.array([1.0, 2.0, 3.0], dtype="float64")
        checked_out = []
        written_files = []
        encoded = encode_array_binref_pooled(arr, pool, checked_out, written_files)

        decoded = _decode_array(encoded, output_path=tmp_path, lazy=True)
        np.testing.assert_array_equal(decoded, arr, strict=True)
        assert not decoded.flags.writeable
        with pytest.raises(ValueError):
            decoded[0] = 99.0
    finally:
        pool.close()


def test_binref_pool_lazy_decode_survives_unlink(tmp_path):
    from tesseract_core.sdk.binref import (
        BinrefWritePool,
        encode_array_binref_pooled,
    )

    if os.name != "posix":
        pytest.skip("the pool and its mmap decode are POSIX-only")

    pool = BinrefWritePool(tmp_path, max_slots=4)
    try:
        arr = np.array([1.0, 2.0, 3.0], dtype="float64")
        checked_out = []
        written_files = []
        encoded = encode_array_binref_pooled(arr, pool, checked_out, written_files)

        mapped_paths = []
        decoded = _decode_array(
            encoded, output_path=tmp_path, lazy=True, mapped_paths=mapped_paths
        )
        # The lazy decode records the backing file so the caller can unlink it.
        assert len(mapped_paths) == 1
        mapped = mapped_paths[0]
        assert mapped.exists()

        # After unlinking, the mmap keeps the inode alive: the view stays valid
        # and read-only, and the disk space is reclaimed.
        mapped.unlink()
        assert not mapped.exists()
        np.testing.assert_array_equal(decoded, arr, strict=True)
        assert not decoded.flags.writeable
    finally:
        pool.close()


def test_HTTPClient_binref_pool_only_created_with_input_path(tmp_path):
    from tesseract_core.sdk.tesseract import HTTPClient

    # experimental_binref_pool=True without an input_path is meaningless (no
    # mounted dir to put pooled files in), so no pool should be created.
    client_no_input_path = HTTPClient("localhost", experimental_binref_pool=True)
    assert client_no_input_path._binref_pool is None

    client_with_input_path = HTTPClient(
        "localhost", input_path=tmp_path, experimental_binref_pool=True
    )
    assert client_with_input_path._binref_pool is not None
    client_with_input_path.close()
    assert client_with_input_path._binref_pool is None


def test_HTTPClient_close_is_idempotent(tmp_path):
    from tesseract_core.sdk.tesseract import HTTPClient

    client = HTTPClient("localhost", input_path=tmp_path, experimental_binref_pool=True)
    client.close()
    # Closing twice must not raise (e.g. via context-manager __exit__ after
    # an explicit close).
    client.close()
    assert client._binref_pool is None


def test_Tesseract_from_url_closes_session_on_exit(mocker):
    """Leaving the context of a from_url Tesseract closes its HTTP session."""
    t = Tesseract.from_url("http://localhost:1234")
    close = mocker.spy(t._client._session, "close")
    with t:
        pass
    close.assert_called_once()


def test_tree_map():
    tree = {
        "a": [10, 20],
        "b": {"c": np.array([30])},
        "d": {"e": np.array([1.0, 2.0, 3.0])},
        "f": "hello",
    }

    encoded = _tree_map(_encode_array, tree, is_leaf=lambda x: hasattr(x, "__array__"))

    assert encoded == {
        "a": [10, 20],
        "b": {
            "c": {
                "shape": (1,),
                "dtype": "int64",
                "data": {"buffer": "HgAAAAAAAAA=", "encoding": "base64"},
            }
        },
        "d": {
            "e": {
                "shape": (3,),
                "dtype": "float64",
                "data": {
                    "buffer": "AAAAAAAA8D8AAAAAAAAAQAAAAAAAAAhA",
                    "encoding": "base64",
                },
            }
        },
        "f": "hello",
    }


class _ForeignDtype:
    """Mimics torch.float32 — has no .name attribute unlike numpy dtypes."""


class _ForeignTensor:
    """Mimics a torch tensor: has .shape, a non-numpy dtype, and supports __array__."""

    def __init__(self, data):
        self._data = np.array(data, dtype=np.float32)
        self.shape = self._data.shape
        self.dtype = _ForeignDtype()

    def __array__(self, dtype=None, copy=None):
        if dtype is not None:
            return self._data.astype(dtype)
        return self._data


def test_encode_array_foreign_tensor():
    """_encode_array should handle non-numpy array-likes (e.g. torch tensors)."""
    tensor = _ForeignTensor([1.0, 2.0, 3.0])
    encoded = _encode_array(tensor)

    assert encoded["shape"] == (3,)
    assert encoded["dtype"] == "float32"
    assert encoded["data"]["encoding"] == "base64"

    decoded = _decode_array(encoded)
    np.testing.assert_array_equal(decoded, [1.0, 2.0, 3.0])


def test_tree_map_with_foreign_tensor():
    """tree_map + _encode_array should work when payloads contain non-numpy arrays."""
    tensor = _ForeignTensor([4.0, 5.0])
    tree = {"inputs": {"x": tensor, "flag": True}}

    encoded = _tree_map(_encode_array, tree, is_leaf=lambda x: hasattr(x, "__array__"))

    assert encoded["inputs"]["flag"] is True
    assert encoded["inputs"]["x"]["shape"] == (2,)
    assert encoded["inputs"]["x"]["dtype"] == "float32"

    decoded = _decode_array(encoded["inputs"]["x"])
    np.testing.assert_array_equal(decoded, [4.0, 5.0])


def test_encode_payload_binref(tmp_path):
    """_encode_payload writes binref files and unlinks them on context exit."""
    arr = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    payload = {"a": arr}

    bin_file = None
    with _encode_payload(
        payload, output_format="json+binref", input_path=tmp_path
    ) as encoded:
        assert encoded["a"]["data"]["encoding"] == "binref"
        bin_name = encoded["a"]["data"]["buffer"].split(":")[0]
        bin_file = tmp_path / bin_name
        assert bin_file.exists()

    # File should be cleaned up after context exit
    assert not bin_file.exists()


def test_encode_payload_cleanup_on_exception(tmp_path):
    """_encode_payload unlinks created binref files even if an exception occurs."""
    arr = np.array([1.0, 2.0], dtype=np.float32)
    payload = {"a": arr}
    bin_file = None

    with (
        pytest.raises(RuntimeError, match="simulated failure"),
        _encode_payload(
            payload, output_format="json+binref", input_path=tmp_path
        ) as encoded,
    ):
        bin_name = encoded["a"]["data"]["buffer"].split(":")[0]
        bin_file = tmp_path / bin_name
        assert bin_file.exists()
        raise RuntimeError("simulated failure")

    assert not bin_file.exists()


def test_encode_payload_with_pool(tmp_path):
    """_encode_payload properly checks out and checks in pool slots."""
    from tesseract_core.sdk.binref import BinrefWritePool

    pool = BinrefWritePool(tmp_path, max_slots=2)
    arr = np.array([10.0, 20.0], dtype=np.float32)
    payload = {"x": arr}

    try:
        with _encode_payload(
            payload, binref_pool=pool, output_format="json+binref"
        ) as encoded:
            assert encoded["x"]["data"]["encoding"] == "binref"
            assert len(pool._free) == 0  # slot checked out
        assert len(pool._free) == 1  # slot returned to pool
    finally:
        pool.close()


def test_encode_payload_cleanup_on_exception_with_pool(tmp_path):
    """_encode_payload returns pool slots even if an exception occurs."""
    from tesseract_core.sdk.binref import BinrefWritePool

    pool = BinrefWritePool(tmp_path, max_slots=2)
    arr = np.array([10.0, 20.0], dtype=np.float32)
    payload = {"x": arr}

    try:
        with (
            pytest.raises(RuntimeError, match="simulated pool failure"),
            _encode_payload(payload, binref_pool=pool, output_format="json+binref"),
        ):
            assert len(pool._free) == 0  # slot checked out
            raise RuntimeError("simulated pool failure")
        assert len(pool._free) == 1  # slot returned to pool despite error
    finally:
        pool.close()


def test_encoding_context_partial_failure_resilience(tmp_path, monkeypatch):
    """EncodingContext.close resiliently cleans up all phases even if one fails."""
    from tesseract_core.sdk.binref import BinrefSlot

    f1 = tmp_path / "f1.bin"
    f2 = tmp_path / "f2.bin"
    f1.touch()
    f2.touch()

    mock_pool = MagicMock()
    mock_slot = MagicMock(spec=BinrefSlot)

    mock_transport = MagicMock()

    orig_unlink = Path.unlink

    def failing_unlink(path_self, *args, **kwargs):
        if path_self == f1:
            raise OSError("permission denied")
        return orig_unlink(path_self, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", failing_unlink)

    ctx = EncodingContext(
        input_dir=tmp_path,
        binref_pool=mock_pool,
        written_files=[f1, f2],
        checked_out_slots=[mock_slot],
        device_transport=mock_transport,
        device_exports=mock_transport.new_exports(),
    )

    with pytest.raises(OSError, match="permission denied"):
        _close_encoding_context(ctx)

    assert not f2.exists()
    mock_pool.checkin.assert_called_once_with(mock_slot)
    mock_transport.release.assert_called_once_with(
        mock_transport.new_exports.return_value
    )
    assert ctx.device_transport is None
    assert ctx.device_exports is None


def test_encoding_context_multiple_errors_collected(tmp_path, monkeypatch):
    """_close_encoding_context accumulates multiple errors across phases."""
    from tesseract_core.sdk.binref import BinrefSlot

    f1 = tmp_path / "f1.bin"
    f1.touch()

    mock_pool = MagicMock()
    mock_pool.checkin.side_effect = RuntimeError("pool checkin failed")
    mock_slot = MagicMock(spec=BinrefSlot)

    orig_unlink = Path.unlink

    def failing_unlink(path_self, *args, **kwargs):
        if path_self == f1:
            raise OSError("unlink failed")
        return orig_unlink(path_self, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", failing_unlink)

    mock_transport = MagicMock()

    ctx = EncodingContext(
        input_dir=tmp_path,
        binref_pool=mock_pool,
        written_files=[f1],
        checked_out_slots=[mock_slot],
        device_transport=mock_transport,
        device_exports=mock_transport.new_exports(),
    )

    exception_group_cls = getattr(builtins, "ExceptionGroup", None)
    if exception_group_cls is not None:
        with pytest.raises(exception_group_cls) as exc_info:
            _close_encoding_context(ctx)
        assert len(exc_info.value.exceptions) == 2
    else:
        with pytest.raises(RuntimeError, match="Multiple errors occurred"):
            _close_encoding_context(ctx)

    mock_transport.release.assert_called_once_with(
        mock_transport.new_exports.return_value
    )
    assert ctx.device_transport is None
    assert ctx.device_exports is None


def test_http_client_binref_payload(tmp_path):
    """HTTPClient transmits payloads with binref encoding when output_format is json+binref."""
    client = HTTPClient("http://localhost:8000", input_path=tmp_path)
    arr = np.array([1.0, 2.0], dtype=np.float32)

    mock_resp = Mock(spec=requests.Response)
    mock_resp.ok = True
    mock_resp.status_code = 200
    mock_resp.content = b'{"result": "ok"}'
    client._session.request = Mock(return_value=mock_resp)

    payload = {"disk": arr}
    res = client._request(
        "apply",
        method="POST",
        payload=payload,
        encoding=RequestedEncoding(output_format="json+binref"),
    )
    assert res == {"result": "ok"}

    sent_body = meteorjson.loads(client._session.request.call_args[1]["data"])
    assert sent_body["disk"]["data"]["encoding"] == "binref"
    bin_name = sent_body["disk"]["data"]["buffer"].split(":")[0]
    # Verify file was cleaned up after request
    assert not (tmp_path / bin_name).exists()


def test_test_endpoint_success_local(dummy_tesseract_package):
    """Test test() endpoint with LocalClient."""
    tess = Tesseract.from_tesseract_api(dummy_tesseract_package / "tesseract_api.py")

    # Should not raise
    tess.test(
        {
            "endpoint": "apply",
            "payload": {
                "inputs": {
                    "a": np.array([1.0, 2.0], dtype=np.float32),
                    "b": np.array([3.0, 4.0], dtype=np.float32),
                    "s": 1,
                }
            },
            "expected_outputs": {"result": np.array([4.0, 6.0], dtype=np.float32)},
        }
    )


def test_test_endpoint_failure_local(dummy_tesseract_package):
    """Test test() endpoint failure with LocalClient."""
    tess = Tesseract.from_tesseract_api(dummy_tesseract_package / "tesseract_api.py")

    with pytest.raises(AssertionError, match="Values are not sufficiently close"):
        tess.test(
            {
                "endpoint": "apply",
                "payload": {
                    "inputs": {
                        "a": np.array([1.0, 2.0], dtype=np.float32),
                        "b": np.array([3.0, 4.0], dtype=np.float32),
                        "s": 1,
                    }
                },
                "expected_outputs": {
                    "result": np.array([999.0, 999.0], dtype=np.float32)
                },
            }
        )


def test_test_endpoint_with_exception_type_local(dummy_tesseract_package):
    """Test test() endpoint with exception type (not string) using LocalClient."""
    tess = Tesseract.from_tesseract_api(dummy_tesseract_package / "tesseract_api.py")

    # Should not raise - exception type passed directly
    tess.test(
        {
            "endpoint": "apply",
            "payload": {
                "inputs": {
                    "a": np.array([1.0, 2.0], dtype=np.float32),
                    "b": np.array([4.0], dtype=np.float32),  # Wrong shape
                    "s": 1,
                }
            },
            "expected_exception": ValidationError,  # Type, not string
        }
    )


def test_check_gradients_success_local(dummy_tesseract_package):
    """check_gradients() passes for a correct gradient, with eps_for overriding one input."""
    tess = Tesseract.from_tesseract_api(dummy_tesseract_package / "tesseract_api.py")

    # Should not raise. The dummy's jacobian is correct; `b` falls back to `eps`.
    tess.check_gradients(
        {
            "a": np.array([1.0, 2.0], dtype=np.float32),
            "b": np.array([3.0, 4.0], dtype=np.float32),
            "s": 1,
        },
        endpoints=["jacobian"],
        eps=1e-2,
        eps_for={"a": 1e-3},
        max_evals=20,
    )


def test_check_gradients_failure_local(dummy_tesseract_package):
    """check_gradients() raises with the report and the seed to rerun it."""
    tess = Tesseract.from_tesseract_api(dummy_tesseract_package / "tesseract_api.py")

    # The dummy's JVP deliberately returns zeros
    with pytest.raises(AssertionError) as excinfo:
        tess.check_gradients(
            {
                "a": np.array([1.0, 2.0], dtype=np.float32),
                "b": np.array([3.0, 4.0], dtype=np.float32),
                "s": 1,
            },
            endpoints=["jacobian_vector_product"],
            eps=1e-2,
            max_evals=5,
            seed=123,
        )

    message = str(excinfo.value)
    assert "Gradient check for jacobian_vector_product failed" in message
    assert "rerun with seed 123" in message


def _make_mock_response(status_code, json_data):
    """Create a mock requests.Response with the given status code and JSON body."""
    resp = Mock(spec=requests.Response)
    resp.status_code = status_code
    resp.ok = status_code < 400
    resp.content = meteorjson.dumps(json_data)
    resp.text = meteorjson.dumps(json_data).decode()
    return resp


def _make_tesseract_with_mock_response(response):
    """Create a Tesseract.from_url instance with a mocked HTTP session."""
    tess = Tesseract.from_url("http://localhost:1234")
    tess._client._session = Mock()
    tess._client._session.request.return_value = response
    return tess


class TestHTTPClientValidationErrors:
    """Test that Tesseract raises proper ValidationErrors for 422 responses over HTTP."""

    def test_builtin_error_type(self):
        """Built-in Pydantic error types are properly reconstructed."""
        response = _make_mock_response(
            422,
            {
                "detail": [
                    {
                        "type": "missing",
                        "loc": ["body", "inputs"],
                        "msg": "Field required",
                        "input": None,
                    }
                ]
            },
        )
        tess = _make_tesseract_with_mock_response(response)

        with pytest.raises(ValidationError) as exc_info:
            tess.apply({"inputs": {}})

        assert exc_info.value.error_count() == 1
        err = exc_info.value.errors()[0]
        assert err["loc"] == ("inputs",)

    @pytest.mark.parametrize(
        "body",
        [b"<html>Unprocessable</html>", meteorjson.dumps({"detail": "bad input"})],
        ids=["not-json", "str-detail"],
    )
    def test_non_pydantic_422_is_reported(self, body):
        """A 422 body that is not a Pydantic error list falls back to a plain error."""
        response = _make_mock_response(422, {})
        response.content = body
        response.text = body.decode()
        tess = _make_tesseract_with_mock_response(response)

        with pytest.raises(RuntimeError, match="Error 422 from Tesseract"):
            tess.apply({"inputs": {}})

    def test_custom_error_type(self):
        """Custom error types (e.g. from PydanticCustomError) don't crash."""
        response = _make_mock_response(
            422,
            {
                "detail": [
                    {
                        "type": "array_non_numeric",
                        "loc": ["body", "inputs", "x"],
                        "msg": "Could not parse value as a numeric array",
                        "input": "hello",
                    }
                ]
            },
        )
        tess = _make_tesseract_with_mock_response(response)

        with pytest.raises(ValidationError) as exc_info:
            tess.apply({"inputs": {}})

        assert exc_info.value.error_count() == 1
        err = exc_info.value.errors()[0]
        assert err["type"] == "array_non_numeric"
        assert err["loc"] == ("inputs", "x")
        assert "numeric array" in err["msg"]

    def test_custom_error_type_with_ctx(self):
        """Custom error types with context are properly reconstructed."""
        response = _make_mock_response(
            422,
            {
                "detail": [
                    {
                        "type": "array_decode_error",
                        "loc": ["body", "inputs", "a"],
                        "msg": "Failed to decode array buffer (json encoding): some error",
                        "input": None,
                        "ctx": {"error": "could not convert string to float"},
                    }
                ]
            },
        )
        tess = _make_tesseract_with_mock_response(response)

        with pytest.raises(ValidationError) as exc_info:
            tess.apply({"inputs": {}})

        assert exc_info.value.error_count() == 1
        err = exc_info.value.errors()[0]
        assert err["type"] == "array_decode_error"
        assert err["loc"] == ("inputs", "a")


def test_stale_keepalive_connection_is_handled(monkeypatch):
    """HTTPClient retries once when session.request raises ConnectionError.

    Tests the contract directly by injecting a one-shot ConnectionError at the
    requests.Session.request layer, avoiding the brittleness of real-socket
    timing (which differs across OS / Python version / urllib3 version) that an
    integration-style test would depend on.
    """
    client = HTTPClient("http://127.0.0.1:1")

    call_count = 0
    response = MagicMock()
    response.status_code = 200
    response.ok = True
    response.content = b'{"status": "ok"}'

    def _fail_once_then_succeed(*args, **kwargs):
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            raise requests.ConnectionError("simulated stale keep-alive")
        return response

    monkeypatch.setattr(client._session, "request", _fail_once_then_succeed)

    result = client._request("health")

    assert result == {"status": "ok"}
    assert call_count == 2


def test_HTTPClient_timeout_fires(free_port):
    """HTTPClient raises a timeout error when the server takes too long to respond."""
    import http.server
    import socketserver
    import threading

    shutdown = threading.Event()

    class SlowHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            shutdown.wait(timeout=10)

        def log_message(self, *args):
            pass  # suppress stderr noise

    httpd = socketserver.TCPServer(("127.0.0.1", free_port), SlowHandler)
    httpd.daemon_threads = True
    server_thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    server_thread.start()

    try:
        client = HTTPClient(f"http://127.0.0.1:{free_port}", timeout=0.5)
        with pytest.raises(requests.exceptions.ReadTimeout):
            client._request("health")
    finally:
        shutdown.set()
        httpd.shutdown()
        server_thread.join(timeout=5)


# ── Choosing a GPU transport, with the server stubbed out ───────────────


def _client_offering(gpu_transports):
    """An HTTPClient whose server offers ``gpu_transports``, without a server."""
    from tesseract_core.sdk.tesseract import ServerCapabilities

    client = HTTPClient("http://127.0.0.1:1")
    client.__dict__["server_capabilities"] = ServerCapabilities(
        output_formats=("json",), gpu_transports=gpu_transports, compressions=None
    )
    return client


def _fake_transport_check(monkeypatch, start=None):
    """Replace the GPU side of the transport check with a no-op.

    ``start`` replaces the client's export step, e.g. to make it fail.
    """
    from types import SimpleNamespace

    import tesseract_core.sdk.tesseract as sdk

    fake_check = SimpleNamespace(
        start_transport_check=start or (lambda transport: ({}, b"", lambda: None)),
        finish_transport_check=lambda transport, array, expected: None,
    )
    monkeypatch.setattr(sdk, "_import_runtime", lambda module, feature: fake_check)


def _answer(status_code, content=b"", headers=None):
    return Mock(
        status_code=status_code,
        ok=status_code < 400,
        text=content.decode(),
        content=content,
        headers=headers or {},
    )


def test_transport_check_is_run_once_unless_the_server_answers_with_an_error(
    monkeypatch,
):
    # An error answer (a proxy's 502 while the server is busy, say) says nothing
    # about whether the transport works, so it raises rather than sticking for the
    # client's lifetime. Any other answer is kept.
    _fake_transport_check(monkeypatch)
    answers = [_answer(502, b"Bad Gateway"), _answer(200, b'{"ok": true}')]
    sent = []

    def send(*args):
        sent.append(args)
        return answers[len(sent) - 1]

    client = _client_offering(("none", "cuda_ipc"))
    monkeypatch.setattr(client, "_send", send)

    with pytest.raises(RuntimeError, match="Bad Gateway"):
        client.check_gpu_transport("cuda_ipc")
    assert client.check_gpu_transport("cuda_ipc") == (True, None)
    assert client.check_gpu_transport("cuda_ipc") == (True, None)
    assert len(sent) == 2


def test_transport_check_failing_in_this_process_is_not_run_again(monkeypatch):
    # What keeps this process from exporting GPU memory (no CUDA, no runtime
    # extra) does not go away while it runs.
    attempts = []

    def start(transport):
        attempts.append(transport)
        raise RuntimeError("no CUDA device")

    _fake_transport_check(monkeypatch, start=start)
    client = _client_offering(("none", "cuda_ipc"))
    for _ in range(2):
        works, reason = client.check_gpu_transport("cuda_ipc")
        assert not works
        assert "no CUDA device" in reason
    assert attempts == ["cuda_ipc"]


def test_transport_the_server_does_not_offer_is_not_checked(monkeypatch):
    # Checking would export GPU memory for nothing, and the server's refusal
    # would read as a problem with this process rather than with the request.
    _fake_transport_check(monkeypatch, start=Mock(side_effect=AssertionError))
    client = _client_offering(("none",))
    with pytest.raises(ValueError, match="does not accept gpu_transport='cuda_ipc'"):
        client.resolve_gpu_transport(RequestedEncoding(gpu_transport="cuda_ipc"))


def test_client_names_the_check_reply_as_done(monkeypatch):
    # The server keeps the array it replies with until the client is done with
    # it, like the arrays of a response.
    _fake_transport_check(monkeypatch)
    client, sent = _recording_client([""])
    send = client._send

    def answer_check(url, *args):
        if url.endswith("/check_gpu_transport"):
            return _answer(200, b'{"ok": true}', {"Tesseract-Exports": "check1"})
        return send(url, *args)

    monkeypatch.setattr(client, "_send", answer_check)
    assert client.check_gpu_transport("cuda_ipc") == (True, None)
    _call(client, gpu_transport=None)
    assert sent[0]["Tesseract-Exports-Done"] == "check1"


def test_transport_check_of_one_server_does_not_wait_for_another(monkeypatch):
    # A check waits for the server to answer, which takes as long as whatever
    # that server is busy with, so it must not hold up checks of other servers.
    import threading

    busy, idle = _client_offering(("cuda_ipc",)), _client_offering(("cuda_ipc",))
    entered, release = threading.Event(), threading.Event()

    def slow_check(transport):
        entered.set()
        release.wait(timeout=10)
        return True, None

    monkeypatch.setattr(busy, "_run_transport_check", slow_check)
    monkeypatch.setattr(idle, "_run_transport_check", lambda transport: (True, None))
    waiting = threading.Thread(target=busy.check_gpu_transport, args=("cuda_ipc",))
    waiting.start()
    try:
        assert entered.wait(timeout=10)
        done = threading.Event()
        threading.Thread(
            target=lambda: (idle.check_gpu_transport("cuda_ipc"), done.set())
        ).start()
        assert done.wait(timeout=5), "the idle server's check waited for the busy one"
    finally:
        release.set()
        waiting.join(timeout=10)


def test_transport_fallback_warning_points_at_the_caller(monkeypatch):
    tess = Tesseract.from_url("http://127.0.0.1:1")
    client = tess._client
    client.__dict__.update(_client_offering(("none", "cuda_ipc")).__dict__)
    monkeypatch.setattr(
        client, "check_gpu_transport", lambda transport: (False, "no shared GPU")
    )
    with pytest.warns(UserWarning, match="no shared GPU") as record:
        assert tess.resolve_gpu_transport() == "none"
    assert record[0].filename == __file__


def _recording_client(answers):
    """An HTTPClient whose requests are recorded and answered from ``answers``."""
    client = _client_offering(("none", "cuda_ipc"))
    sent = []

    def request(**kwargs):
        sent.append(kwargs.get("headers") or {})
        answer = answers[len(sent) - 1]
        if isinstance(answer, Exception):
            raise answer
        return _answer(200, b"{}", {"Tesseract-Exports": answer})

    client._session.request = request
    return client, sent


def _call(client, gpu_transport="cuda_ipc"):
    client._request(
        "apply",
        "POST",
        {"inputs": {}},
        encoding=RequestedEncoding(gpu_transport=gpu_transport),
    )


def test_client_names_the_responses_it_has_decoded():
    # The server keeps a response's GPU exports until the client says it is done
    # with them, which it does on its next request, or when it closes.
    client, sent = _recording_client(["id1", "id2", ""])
    _call(client)
    _call(client)
    client.close()
    assert [headers.get("Tesseract-Exports-Done") for headers in sent] == [
        "",
        "id1",
        "id2",
    ]


def test_client_without_a_gpu_transport_sends_no_export_names():
    client, sent = _recording_client([""])
    _call(client, gpu_transport=None)
    assert "Tesseract-Exports-Done" not in sent[0]


def test_export_names_are_sent_again_after_a_failed_request():
    client, sent = _recording_client(["id1", RuntimeError("connection refused"), "id3"])
    _call(client)
    with pytest.raises(RuntimeError, match="connection refused"):
        _call(client)
    _call(client)
    assert [headers.get("Tesseract-Exports-Done") for headers in sent] == [
        "",
        "id1",
        "id1",
    ]


def test_validate_mirrors_the_endpoint(dummy_tesseract_location):
    t = Tesseract.from_tesseract_api(dummy_tesseract_location / "tesseract_api.py")
    inputs = {"a": np.ones(3), "b": np.ones(3), "s": 1.0}

    assert t.validate("apply", inputs=inputs) is None
    assert (
        t.validate("jacobian", inputs=inputs, jac_inputs=["a"], jac_outputs=["result"])
        is None
    )
    abstract = {
        "a": {"dtype": "float64", "shape": [3]},
        "b": {"dtype": "float64", "shape": [3]},
    }
    assert t.validate("abstract_eval", abstract_inputs=abstract) is None

    invalid = {**inputs, "s": "not a number"}
    with pytest.raises(ValidationError) as expected:
        t.apply(invalid)
    with pytest.raises(ValidationError) as raised:
        t.validate("apply", inputs=invalid)
    assert raised.value.errors() == expected.value.errors()

    with pytest.raises(NotImplementedError):
        t.validate("health")
