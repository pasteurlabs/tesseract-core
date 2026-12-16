# Copyright 2025 Pasteur Labs. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

import base64
import json
import os
import platform
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from textwrap import dedent

import numpy as np
import pytest
import requests
import uvicorn
from fastapi.testclient import TestClient
from typeguard import suppress_type_checks

from tesseract_core.runtime.config import get_config
from tesseract_core.runtime.serve import create_rest_api, serve

test_input = {
    "a": [1.0, 2.0, 3.0],
    "b": [1, 1, 1],
    "s": 2.5,
}


def is_wsl():
    """Check if the current environment is WSL."""
    kernel = platform.uname().release
    return "Microsoft" in kernel or "WSL" in kernel


def array_from_json(json_data, base_dir=None):
    encoding = json_data["data"]["encoding"]
    if encoding == "base64":
        decoded_buffer = base64.b64decode(json_data["data"]["buffer"])
        array = np.frombuffer(decoded_buffer, dtype=json_data["dtype"]).reshape(
            json_data["shape"]
        )
    elif encoding == "json":
        array = np.array(json_data["data"]["buffer"], dtype=json_data["dtype"]).reshape(
            json_data["shape"]
        )
    elif encoding == "binref":
        binfile, offset = json_data["data"]["buffer"].split(":")
        length = np.prod(json_data["shape"]) * np.dtype(json_data["dtype"]).itemsize
        with open(base_dir / binfile, "rb") as f:
            f.seek(int(offset))
            decoded_buffer = f.read(length)
        array = np.frombuffer(decoded_buffer, dtype=json_data["dtype"]).reshape(
            json_data["shape"]
        )
    else:
        raise ValueError(f"Unsupported encoding: {encoding}")

    return array


def model_to_json(model):
    return json.loads(model.model_dump_json())


@pytest.fixture
def http_client(dummy_tesseract_module):
    """A test HTTP client."""
    rest_api = create_rest_api(dummy_tesseract_module)
    return TestClient(rest_api)


@pytest.mark.parametrize(
    "format",
    [
        "json",
        "json+base64",
        "json+binref",
    ],
)
def test_create_rest_api_apply_endpoint(http_client, dummy_tesseract_module, format):
    """Test we can get an Apply endpoint from generated API."""
    test_inputs = dummy_tesseract_module.InputSchema.model_validate(test_input)

    response = http_client.post(
        "/apply",
        json={"inputs": model_to_json(test_inputs)},
        headers={"Accept": f"application/{format}"},
        params={"run_id": "test_job"},
    )

    assert response.status_code == 200, response.text

    result = array_from_json(response.json()["result"], Path(get_config().output_path))
    assert np.array_equal(result, np.array([3.5, 6.0, 8.5]))


@pytest.mark.parametrize(
    "run_id", ["/../../escaped", "..\\..\\escaped", "run.1", "has space", ""]
)
def test_apply_rejects_an_invalid_run_id(http_client, dummy_tesseract_module, run_id):
    """A run_id may only use letters, digits, '-' and '_'."""
    output_path = Path(get_config().output_path)
    test_inputs = dummy_tesseract_module.InputSchema.model_validate(test_input)
    response = http_client.post(
        "/apply",
        json={"inputs": model_to_json(test_inputs)},
        params={"run_id": run_id},
    )
    assert response.status_code == 400, response.text
    assert "run_id" in response.json()["detail"]
    assert not (output_path.parent / "escaped").exists()


def test_apply_rejects_cuda_ipc_as_output_format(dummy_tesseract_module):
    """``json+cuda_ipc`` is not a host output format and is refused via Accept.

    cuda_ipc is a GPU *transport* (chosen by the server's ``gpu_transport``
    config), not a host-array output format, so it is never an accepted
    ``Accept`` value regardless of configuration.
    """
    from tesseract_core.runtime.config import update_config

    update_config(gpu_transport="none")
    client = TestClient(
        create_rest_api(dummy_tesseract_module), raise_server_exceptions=False
    )
    test_inputs = dummy_tesseract_module.InputSchema.model_validate(test_input)
    response = client.post(
        "/apply",
        json={"inputs": model_to_json(test_inputs)},
        headers={"Accept": "application/json+cuda_ipc"},
    )
    assert response.status_code == 406, response.text
    detail = response.json()["detail"]
    assert "json+cuda_ipc" in detail["message"]
    assert detail["available_formats"] == ["json", "json+base64", "json+binref"]


def test_apply_unknown_output_format_is_not_acceptable(dummy_tesseract_module):
    """An Accept header naming a format the runtime does not know is a client error.

    The 406 body lists what the server does offer, so a client can fall back.
    """
    client = TestClient(
        create_rest_api(dummy_tesseract_module), raise_server_exceptions=False
    )
    test_inputs = dummy_tesseract_module.InputSchema.model_validate(test_input)
    response = client.post(
        "/apply",
        json={"inputs": model_to_json(test_inputs)},
        headers={"Accept": "application/json+nonsense"},
    )
    assert response.status_code == 406, response.text
    detail = response.json()["detail"]
    assert "json+nonsense" in detail["message"]
    assert set(detail["available_formats"]) >= {"json", "json+base64", "json+binref"}


def test_apply_rejects_an_accept_header_with_nothing_on_offer(dummy_tesseract_module):
    """A header naming only types the server cannot produce is a 406."""
    client = TestClient(
        create_rest_api(dummy_tesseract_module), raise_server_exceptions=False
    )
    test_inputs = dummy_tesseract_module.InputSchema.model_validate(test_input)
    response = client.post(
        "/apply",
        json={"inputs": model_to_json(test_inputs)},
        headers={"Accept": "text/html"},
    )
    assert response.status_code == 406, response.text


@pytest.mark.parametrize(
    "accept,expected_encoding",
    [
        # Whatever a client happens to send, the server answers in a format it
        # actually offers, and only refuses when it can offer none.
        ("application/json, text/plain, */*", "json"),
        ("text/html,application/xhtml+xml,*/*;q=0.8", "json"),
        ("application/*", "json"),
        ("APPLICATION/JSON", "json"),
        ("application/json;q=0.9", "json"),
        ("", "json"),
        ("text/html, application/json+base64", "base64"),
        ("application/json+nonsense, application/json+binref", "binref"),
        # Higher q wins, even when it is listed second.
        ("application/json;q=0.2, application/json+base64;q=0.8", "base64"),
    ],
)
def test_apply_negotiates_the_best_offered_format(
    http_client, dummy_tesseract_module, accept, expected_encoding
):
    """Media ranges are honoured by q-value, and wildcards fall back to the default."""
    test_inputs = dummy_tesseract_module.InputSchema.model_validate(test_input)
    response = http_client.post(
        "/apply",
        json={"inputs": model_to_json(test_inputs)},
        headers={"Accept": accept},
    )
    assert response.status_code == 200, response.text
    assert response.json()["result"]["data"]["encoding"] == expected_encoding
    # The Content-Type names the format produced, not the header sent.
    assert response.headers["content-type"].startswith("application/json")


@pytest.mark.parametrize(
    "accept",
    [
        "application/json+nonsense",
        # cuda_ipc is not enabled in the default config
        "application/json+base64; gpu_transport=cuda_ipc",
        "application/json+base64; compression=zstd",
    ],
)
def test_unacceptable_encoding_is_rejected_before_running(
    dummy_tesseract_module, monkeypatch, accept
):
    """Negotiation fails before the endpoint does any work."""
    calls = []

    def apply_that_records(inputs):
        calls.append(inputs)
        return dummy_tesseract_module.OutputSchema(result=np.zeros(3))

    monkeypatch.setattr(dummy_tesseract_module, "apply", apply_that_records)
    client = TestClient(
        create_rest_api(dummy_tesseract_module), raise_server_exceptions=False
    )
    test_inputs = dummy_tesseract_module.InputSchema.model_validate(test_input)
    response = client.post(
        "/apply",
        json={"inputs": model_to_json(test_inputs)},
        headers={"Accept": accept},
    )
    assert response.status_code == 406, response.text
    assert calls == []
    detail = response.json()["detail"]
    assert detail["available_gpu_transports"] == ["none"]
    assert detail["available_compressions"] == ["none", "lz4"]


@pytest.mark.parametrize(
    ("media_range", "expected"),
    [
        ("application/json+base64", ("application/json+base64", {})),
        (
            "application/json+base64; gpu_transport=cuda_ipc; compression=lz4",
            (
                "application/json+base64",
                {"gpu_transport": "cuda_ipc", "compression": "lz4"},
            ),
        ),
        # No space after ';' parses the same
        (
            "application/json;compression=none",
            ("application/json", {"compression": "none"}),
        ),
        # Case-insensitive type and names; quoted values are unwrapped
        (
            'Application/JSON+binref; Charset=utf-8; q=0.5; compression="lz4"',
            (
                "application/json+binref",
                {"charset": "utf-8", "q": "0.5", "compression": "lz4"},
            ),
        ),
    ],
)
def test_parse_media_range(media_range, expected):
    from tesseract_core.runtime.serve import parse_media_range

    assert parse_media_range(media_range) == expected


@pytest.mark.parametrize(
    ("gpu_transport", "compression", "accept", "expected"),
    [
        # Without an Accept header, the configured defaults apply...
        ("none", None, None, ("json", "none", None)),
        ("none", "lz4", None, ("json", "none", "lz4")),
        # ...except for the GPU transport, which is only used when requested.
        ("cuda_ipc", None, None, ("json", "none", None)),
        ("cuda_ipc", None, "application/json+base64", ("json+base64", "none", None)),
        (
            "cuda_ipc",
            None,
            "application/*; gpu_transport=cuda_ipc",
            ("json", "cuda_ipc", None),
        ),
        # Several transports are spelled as in TESSERACT_GPU_TRANSPORT.
        (
            "nixl,cuda_ipc",
            None,
            "application/*; gpu_transport=cuda_ipc",
            ("json", "cuda_ipc", None),
        ),
        # A range the server cannot produce falls through to the next one.
        (
            "none",
            None,
            "application/json+base64; gpu_transport=cuda_ipc, application/json+binref",
            ("json+binref", "none", None),
        ),
        # Explicit "none" disables a configured compression.
        (
            "none",
            "lz4",
            "application/json+base64; compression=none",
            ("json+base64", "none", None),
        ),
    ],
)
def test_negotiate_encoding(gpu_transport, compression, accept, expected):
    from tesseract_core.runtime.config import update_config
    from tesseract_core.runtime.serve import negotiate_encoding

    update_config(gpu_transport=gpu_transport, compression=compression)
    assert tuple(negotiate_encoding(accept)) == expected


def test_gpu_transports_reach_the_server_process(monkeypatch):
    """serve() hands its config to the server process through the environment."""
    from tesseract_core.runtime.config import (
        config_overrides_as_env,
        get_config,
        override_config,
        update_config,
    )
    from tesseract_core.runtime.file_interactions import available_gpu_transports

    update_config(gpu_transport=["cuda_ipc"])
    for key, value in config_overrides_as_env().items():
        monkeypatch.setenv(key, value)

    with override_config():
        assert get_config().gpu_transport == ("cuda_ipc",)
        assert available_gpu_transports() == ("none", "cuda_ipc")


def test_gpu_transport_inputs_rejected_when_not_enabled(dummy_tesseract_module):
    """The server rejects by-reference inputs it has not been configured to accept.

    Checked before the transport is touched, so this needs no GPU.
    """
    client = TestClient(
        create_rest_api(dummy_tesseract_module), raise_server_exceptions=False
    )
    inputs = model_to_json(
        dummy_tesseract_module.InputSchema.model_validate(test_input)
    )
    inputs["a"] = {
        "object_type": "array",
        "shape": [3],
        "dtype": "float64",
        # Well-formed descriptor for a handle that does not exist
        "data": {
            "buffer": f"00000000-0000-0000-0000-000000000000:{'A' * 88}:0:24",
            "encoding": "cuda_ipc",
        },
    }
    response = client.post("/apply", json={"inputs": inputs})
    assert response.status_code == 422, response.text
    assert "not enabled" in response.text


def test_check_gpu_transport_route(dummy_tesseract_module):
    """Clients check a GPU transport at a route that exists only when one is enabled.

    It stays out of the schema clients read endpoints from, and answers requests
    it cannot serve without touching the GPU, so this needs no GPU.
    """
    from tesseract_core.runtime.config import update_config

    client = TestClient(create_rest_api(dummy_tesseract_module))
    assert client.post("/check_gpu_transport", json={}).status_code == 404

    update_config(gpu_transport="cuda_ipc")
    client = TestClient(create_rest_api(dummy_tesseract_module))
    assert "/check_gpu_transport" not in client.get("/openapi.json").json()["paths"]

    reply = client.post("/check_gpu_transport", json={"gpu_transport": "none"})
    assert reply.json()["ok"] is False
    assert "not enabled" in reply.json()["reason"]

    malformed = {"gpu_transport": "cuda_ipc", "array": {"dtype": "float32"}}
    reply = client.post("/check_gpu_transport", json=malformed)
    assert reply.json()["ok"] is False
    assert "expected a uint8 array" in reply.json()["reason"]


def test_serve_gpu_transport_refuses_several_workers(monkeypatch):
    """A GPU transport needs a single worker, which keeps every response's exports."""
    from tesseract_core.runtime.config import update_config

    def fail_run(*args, **kwargs):
        pytest.fail("the server was started")

    monkeypatch.setattr(uvicorn, "run", fail_run)
    update_config(gpu_transport="cuda_ipc")
    with pytest.raises(ValueError, match="more than one worker"):
        serve("localhost", 8000, num_workers=2)


def test_serve_hands_config_to_spawned_workers(monkeypatch, tmp_path):
    """Workers are new processes, so config set in this one must reach them through the environment."""
    from tesseract_core.runtime.config import update_config

    seen = {}
    monkeypatch.setattr(uvicorn, "run", lambda *a, **kw: seen.update(os.environ))
    monkeypatch.setattr(os, "environ", {})
    update_config(input_path=str(tmp_path), debug=False, compression=None)
    serve("localhost", 8000, num_workers=2)
    assert seen["TESSERACT_INPUT_PATH"] == str(tmp_path)
    assert seen["TESSERACT_DEBUG"] == "0"
    assert "TESSERACT_COMPRESSION" not in seen


def test_create_rest_api_jacobian_endpoint(http_client, dummy_tesseract_module):
    """Test we can get a Jacobian endpoint from generated API."""
    test_inputs = dummy_tesseract_module.InputSchema.model_validate(test_input)

    response = http_client.post(
        "/jacobian",
        json={
            "inputs": model_to_json(test_inputs),
            "jac_inputs": ["a", "b"],
            "jac_outputs": ["result"],
        },
    )

    assert response.status_code == 200, response.text
    result = response.json()
    expected = dummy_tesseract_module.jacobian(test_inputs, {"a", "b"}, {"result"})

    assert result.keys() == expected.keys()
    assert np.array_equal(
        array_from_json(result["result"]["a"]), expected["result"]["a"]
    )


def test_create_rest_api_generates_health_endpoint(http_client):
    """Test we can get health endpoint from generated API."""
    response = http_client.get("/health")
    assert response.json() == {"status": "ok"}


def test_post_abstract_eval(http_client):
    payload = {
        "inputs": {
            "a": {"dtype": "float64", "shape": [4]},
            "b": {"dtype": "float64", "shape": [4]},
            "s": 1.0,
            "normalize": False,
        }
    }
    response = http_client.post("/abstract_eval", json=payload)

    assert response.status_code == 200, response.text
    assert response.json() == {"result": {"shape": [4], "dtype": "float32"}}


def test_post_abstract_eval_throws_validation_errors(http_client):
    response = http_client.post("/abstract_eval", json={"what": {"is": "this"}})

    assert response.status_code == 422, response.text
    errors = response.json()["detail"]
    error_types = [e["type"] for e in errors]

    assert "missing" in error_types
    assert "extra_forbidden" in error_types

    extra = next(e for e in errors if e["type"] == "extra_forbidden")
    assert extra["loc"] == ["body", "what"]
    assert extra["msg"] == "Unexpected field (expected one of: inputs)"


def test_get_openapi_schema(http_client):
    response = http_client.get("/openapi.json")

    assert response.status_code == 200, response.text
    assert response.json()["info"]["title"] == "Tesseract"
    assert response.json()["paths"]
    # The run_id query parameter is intended to be hidden
    assert "run_id" not in response.json()


def test_openapi_schema_advertises_encodings(dummy_tesseract_module):
    """Clients can read which encodings this server accepts from openapi.json.

    A configured GPU transport is advertised separately and never appears among
    the output formats, which are always the same three.
    """
    from tesseract_core.runtime.config import update_config

    update_config(gpu_transport="none")
    client = TestClient(create_rest_api(dummy_tesseract_module))
    schema = client.get("/openapi.json").json()
    assert schema["x-supported-output-formats"] == [
        "json",
        "json+base64",
        "json+binref",
    ]
    assert schema["x-supported-gpu-transports"] == ["none"]
    assert schema["x-supported-compressions"] == ["none", "lz4"]

    update_config(gpu_transport="cuda_ipc")
    client = TestClient(create_rest_api(dummy_tesseract_module))
    schema = client.get("/openapi.json").json()
    assert schema["x-supported-output-formats"] == [
        "json",
        "json+base64",
        "json+binref",
    ]
    assert schema["x-supported-gpu-transports"] == ["none", "cuda_ipc"]


@pytest.mark.skipif(
    is_wsl(),
    reason="flaky on Windows",
)
def test_threading_sanity(tmpdir, free_port, serve_in_subprocess):
    """Test with a Tesseract that requires to be run in the main thread.

    This is important so we don't require users to be aware of threading issues.
    """
    TESSERACT_API = dedent(
        """
    import threading
    from pydantic import BaseModel

    assert threading.current_thread() == threading.main_thread()

    class InputSchema(BaseModel):
        pass

    class OutputSchema(BaseModel):
        pass

    def apply(input: InputSchema) -> OutputSchema:
        assert threading.current_thread() == threading.main_thread()
        return OutputSchema()
    """
    )

    api_file = tmpdir / "tesseract_api.py"

    with open(api_file, "w") as f:
        f.write(TESSERACT_API)

    # We can't run the server in the same process because it will use threading under the hood
    # so we need to spawn a new process instead
    with serve_in_subprocess(api_file, free_port) as url:
        response = requests.post(f"{url}/apply", json={"inputs": {}})
        assert response.status_code == 200, response.text


@pytest.mark.skipif(
    is_wsl() or sys.platform == "win32",
    reason="flaky on Windows",
)
def test_multiple_workers(tmpdir, free_port, serve_in_subprocess):
    """Test that the server can be run with multiple worker processes."""
    TESSERACT_API = dedent(
        """
    import time
    import multiprocessing
    from pydantic import BaseModel

    class InputSchema(BaseModel):
        pass

    class OutputSchema(BaseModel):
        pid: int

    def apply(input: InputSchema) -> OutputSchema:
        return OutputSchema(pid=multiprocessing.current_process().pid)
    """
    )

    api_file = tmpdir / "tesseract_api.py"

    with open(api_file, "w") as f:
        f.write(TESSERACT_API)

    with serve_in_subprocess(api_file, free_port, num_workers=2) as url:
        # Fire back-to-back requests to the server and check that they are handled
        # by different workers (i.e. different PIDs)
        post_request = lambda _: requests.post(f"{url}/apply", json={"inputs": {}})

        with ThreadPoolExecutor(max_workers=4) as executor:
            # Fire a lot of requests in parallel
            futures = executor.map(post_request, range(100))
            responses = list(futures)

        # Check that all responses are 200
        for response in responses:
            assert response.status_code == 200, response.text

        # Check that not all pids are the same
        # (i.e. the requests were handled by different workers)
        pids = {response.json()["pid"] for response in responses}
        assert len(pids) > 1, "All requests were handled by the same worker"


@pytest.mark.parametrize("accept", ["application/json", "text/html, application/json"])
def test_debug_mode(dummy_tesseract_module, monkeypatch, accept):
    from tesseract_core.runtime.config import update_config

    def apply_that_raises(inputs):
        raise ValueError("This is a test error")

    monkeypatch.setattr(dummy_tesseract_module, "apply", apply_that_raises)

    update_config(debug=False, api_path=dummy_tesseract_module.__file__)
    rest_api = create_rest_api(dummy_tesseract_module)
    http_client = TestClient(rest_api, raise_server_exceptions=False)

    response = http_client.post(
        "/apply",
        headers={"Accept": accept},
        json={
            "inputs": model_to_json(
                dummy_tesseract_module.InputSchema.model_validate(test_input)
            )
        },
    )
    assert response.status_code == 500, response.text
    assert response.headers["content-type"] == "text/plain; charset=utf-8"
    assert response.text.startswith("Internal Server Error.")
    assert "server log" in response.text
    assert "TESSERACT_DEBUG=1" in response.text
    assert "content/how-to/debugging.html#debug-mode" in response.text
    assert "Traceback" not in response.text
    assert "This is a test error" not in response.text
    assert "/test" not in rest_api.openapi()["paths"]

    update_config(debug=True, api_path=dummy_tesseract_module.__file__)
    rest_api = create_rest_api(dummy_tesseract_module)
    http_client = TestClient(rest_api, raise_server_exceptions=False)

    response = http_client.post(
        "/apply",
        headers={"Accept": accept},
        json={
            "inputs": model_to_json(
                dummy_tesseract_module.InputSchema.model_validate(test_input)
            )
        },
    )
    assert response.status_code == 500, response.text
    assert "This is a test error" in response.text
    if "text/html" in accept:
        assert response.headers["content-type"] == "text/html; charset=utf-8"
    else:
        assert response.headers["content-type"] == "text/plain; charset=utf-8"
        assert "Traceback" in response.text
    assert "TESSERACT_DEBUG=1" not in response.text
    assert "/test" in rest_api.openapi()["paths"]


@pytest.mark.parametrize("debug", [False, True])
@pytest.mark.parametrize("error_size", [0, 128 * 1024])
def test_server_error_over_http(
    tmp_path, free_port, serve_in_subprocess, capsys, debug, error_size
):
    """Real HTTP errors give guidance without losing tracebacks in server logs."""
    from tesseract_core import Tesseract

    api_file = tmp_path / "tesseract_api.py"
    api_file.write_text(
        dedent(
            f"""\
            from pydantic import BaseModel

            class InputSchema(BaseModel):
                x: float

            class OutputSchema(BaseModel):
                y: float

            def apply(inputs: InputSchema) -> OutputSchema:
                raise ValueError("boom" + "x" * {error_size})
            """
        ),
        encoding="utf-8",
    )
    with serve_in_subprocess(
        api_file,
        free_port,
        env={"TESSERACT_DEBUG": str(int(debug))},
    ) as url:
        response = requests.post(f"{url}/apply", json={"inputs": {"x": 1}}, timeout=10)
        assert response.status_code == 500
        assert response.headers["content-type"] == "text/plain; charset=utf-8"
        if debug:
            assert "Traceback" in response.text
            assert "ValueError: boom" in response.text
            assert "TESSERACT_DEBUG=1" not in response.text
        else:
            assert response.text.count("TESSERACT_DEBUG=1") == 1
            assert "Traceback" not in response.text
            assert "boom" not in response.text

        with (
            Tesseract.from_url(url, timeout=10) as tess,
            pytest.raises(RuntimeError) as exc_info,
        ):
            tess.apply({"x": 1})
        message = str(exc_info.value)
        assert message == f"Error 500 from Tesseract: {response.text}"

    server_logs = capsys.readouterr().out
    assert "Traceback" in server_logs
    assert "ValueError: boom" in server_logs


def test_custom_validation_error_over_http(dummy_tesseract_module):
    """Custom array validation errors are properly reconstructed as ValidationErrors via the SDK."""
    from pydantic import ValidationError as PydanticValidationError

    from tesseract_core import Tesseract

    rest_api = create_rest_api(dummy_tesseract_module)
    test_client = TestClient(rest_api, raise_server_exceptions=False)

    tess = Tesseract.from_url("http://testserver")
    test_client.headers["Content-Type"] = "application/json"
    tess._client._session = test_client
    # httpx responses lack the .ok the SDK checks when fetching the schema
    tess._client.openapi_schema = rest_api.openapi()

    # Send a properly structured encoded array with non-numeric data in the buffer
    # to trigger a custom PydanticCustomError (array_decode_error) on the server
    non_numeric_array = {
        "object_type": "array",
        "shape": [2],
        "dtype": "float32",
        "data": {"buffer": ["not", "numeric"], "encoding": "json"},
    }
    valid_array = {
        "object_type": "array",
        "shape": [2],
        "dtype": "float32",
        "data": {"buffer": [1, 2], "encoding": "json"},
    }

    # The injected TestClient returns httpx responses instead of requests ones,
    # which trips typeguard's return type check on HTTPClient._send
    with suppress_type_checks(), pytest.raises(PydanticValidationError) as exc_info:
        tess.apply({"a": non_numeric_array, "b": valid_array, "s": 1})

    err_types = {e["type"] for e in exc_info.value.errors()}
    assert "array_decode_error" in err_types


def test_apply_encodes_arrays_with_configured_compression(dummy_tesseract_module):
    """Served endpoints respect the configured compression setting (e.g. lz4)."""
    import lz4.frame

    from tesseract_core.runtime.config import update_config

    update_config(compression="lz4")
    try:
        client = TestClient(
            create_rest_api(dummy_tesseract_module), raise_server_exceptions=False
        )
        test_inputs = dummy_tesseract_module.InputSchema.model_validate(test_input)
        response = client.post(
            "/apply",
            json={"inputs": model_to_json(test_inputs)},
            headers={"Accept": "application/json+base64"},
        )
        assert response.status_code == 200, response.text
        array_data = response.json()["result"]["data"]
        assert array_data.get("compression") == "lz4"

        # Verify buffer decompresses and matches expected data
        compressed_bytes = base64.b64decode(array_data["buffer"])
        decompressed_bytes = lz4.frame.decompress(compressed_bytes)
        result = np.frombuffer(
            decompressed_bytes, dtype=response.json()["result"]["dtype"]
        ).reshape(response.json()["result"]["shape"])
        assert np.array_equal(result, np.array([3.5, 6.0, 8.5]))

        # Also test with binref output format
        response_binref = client.post(
            "/apply",
            json={"inputs": model_to_json(test_inputs)},
            headers={"Accept": "application/json+binref"},
        )
        assert response_binref.status_code == 200, response_binref.text
        binref_data = response_binref.json()["result"]["data"]
        assert binref_data.get("compression") == "lz4"
    finally:
        update_config(compression=None)


def test_apply_accept_compression_param_overrides_config(dummy_tesseract_module):
    """An Accept ``compression=...`` parameter overrides server config per request."""
    from tesseract_core.runtime.config import update_config

    client = TestClient(
        create_rest_api(dummy_tesseract_module), raise_server_exceptions=False
    )
    test_inputs = dummy_tesseract_module.InputSchema.model_validate(test_input)

    # 1. Server config is None, but client specifies compression=lz4 in Accept header
    update_config(compression=None)
    response = client.post(
        "/apply",
        json={"inputs": model_to_json(test_inputs)},
        headers={"Accept": "application/json+base64; compression=lz4"},
    )
    assert response.status_code == 200, response.text
    array_data = response.json()["result"]["data"]
    assert array_data.get("compression") == "lz4"

    # 2. Server config is lz4, but client specifies compression=none in Accept header
    update_config(compression="lz4")
    try:
        response_none = client.post(
            "/apply",
            json={"inputs": model_to_json(test_inputs)},
            headers={"Accept": "application/json+base64; compression=none"},
        )
        assert response_none.status_code == 200, response_none.text
        array_data_none = response_none.json()["result"]["data"]
        assert (
            "compression" not in array_data_none
            or array_data_none["compression"] is None
        )
    finally:
        update_config(compression=None)

    # 3. Invalid compression parameter in Accept header is rejected
    response_invalid = client.post(
        "/apply",
        json={"inputs": model_to_json(test_inputs)},
        headers={"Accept": "application/json+base64; compression=invalid"},
    )
    assert response_invalid.status_code >= 400


def _payloads(dummy_tesseract_module):
    """A valid payload for each endpoint of the dummy Tesseract."""
    inputs = model_to_json(
        dummy_tesseract_module.InputSchema.model_validate(test_input)
    )
    vector = {
        "object_type": "array",
        "shape": [3],
        "dtype": "float64",
        "data": {"buffer": [1.0, 1.0, 1.0], "encoding": "json"},
    }
    return {
        "apply": {"inputs": inputs},
        "jacobian": {"inputs": inputs, "jac_inputs": ["a"], "jac_outputs": ["result"]},
        "jacobian_vector_product": {
            "inputs": inputs,
            "jvp_inputs": ["a"],
            "jvp_outputs": ["result"],
            "tangent_vector": {"a": vector},
        },
        "vector_jacobian_product": {
            "inputs": inputs,
            "vjp_inputs": ["a"],
            "vjp_outputs": ["result"],
            "cotangent_vector": {"result": vector},
        },
        "abstract_eval": {
            "inputs": {
                "a": {"dtype": "float64", "shape": [3]},
                "b": {"dtype": "float64", "shape": [3]},
                "s": 1.0,
            }
        },
    }


ENDPOINTS_WITH_PAYLOAD = [
    "apply",
    "jacobian",
    "jacobian_vector_product",
    "vector_jacobian_product",
    "abstract_eval",
]


@pytest.mark.parametrize("endpoint", ENDPOINTS_WITH_PAYLOAD)
def test_validate_accepts_a_valid_payload_without_running_the_endpoint(
    dummy_tesseract_module, monkeypatch, endpoint
):
    def must_not_run(*args, **kwargs):
        raise AssertionError(f"{endpoint} ran")

    monkeypatch.setattr(dummy_tesseract_module, endpoint, must_not_run)
    client = TestClient(create_rest_api(dummy_tesseract_module))
    payload = _payloads(dummy_tesseract_module)[endpoint]

    response = client.post(f"/validate_{endpoint}", json=payload)
    assert response.status_code == 200, response.text
    assert response.json() is None


@pytest.mark.parametrize("endpoint", ENDPOINTS_WITH_PAYLOAD)
def test_validate_reports_the_same_errors_as_the_endpoint(
    http_client, dummy_tesseract_module, endpoint
):
    payload = _payloads(dummy_tesseract_module)[endpoint]
    payload["inputs"] = {**payload["inputs"], "s": "not a number", "extra": 1}

    expected = http_client.post(f"/{endpoint}", json=payload)
    response = http_client.post(f"/validate_{endpoint}", json=payload)

    assert expected.status_code == 422, expected.text
    assert response.status_code == 422, response.text
    assert response.json() == expected.json()


def test_validate_endpoints_take_the_endpoints_own_request_schema(http_client):
    paths = http_client.get("/openapi.json").json()["paths"]

    def request_schema(path):
        return paths[path]["post"]["requestBody"]["content"]["application/json"]

    for endpoint in ENDPOINTS_WITH_PAYLOAD:
        assert request_schema(f"/validate_{endpoint}") == request_schema(f"/{endpoint}")
    assert "/validate_health" not in paths
