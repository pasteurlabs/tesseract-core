# Copyright 2025 Pasteur Labs. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

import copy
import json
import os
import re
import signal
import stat
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from copy import deepcopy
from pathlib import Path

import boto3
import fsspec
import numpy as np
import pytest
import requests
import typer
from moto.server import ThreadedMotoServer

from tesseract_core.runtime import cli as runtime_cli
from tesseract_core.runtime.cli import CONFIG_FIELDS, _add_user_commands_to_cli
from tesseract_core.runtime.cli import app as cli_cmd
from tesseract_core.runtime.file_interactions import output_to_bytes

test_input = {
    "a": [1.0, 2.0, 3.0],
    "b": [1, 1, 1],
    "s": 2.5,
}
test_input_binref = {
    "a": {
        "object_type": "array",
        "shape": [3],
        "dtype": "float64",
        "data": {
            "buffer": "data.bin",
            "encoding": "binref",
        },
    },
    "b": {
        "object_type": "array",
        "shape": [3],
        "dtype": "int64",
        "data": {
            "buffer": "data.bin:24",
            "encoding": "binref",
        },
    },
    "s": test_input["s"],
}


@pytest.fixture(autouse=True)
def use_dummy_tesseract(dummy_tesseract):
    yield


@pytest.fixture(scope="module")
def test_s3_server():
    """Fixture to run a mocked AWS server for testing."""
    current_conf = copy.deepcopy(fsspec.config.conf)

    server = ThreadedMotoServer(ip_address="127.0.0.1", port=0)
    server.start()

    os.environ.update(
        AWS_ACCESS_KEY_ID="dummy-access-key",
        AWS_SECRET_ACCESS_KEY="dummy-access-key-secret",
        AWS_DEFAULT_REGION="us-east-1",
    )

    try:
        host, port = server.get_host_and_port()

        moto_server = f"http://{host}:{port}"

        client = boto3.client("s3", endpoint_url=moto_server)
        client.create_bucket(Bucket="test-bucket")

        client.put_object(
            Bucket="test-bucket",
            Key="foo.json",
            Body=json.dumps({"inputs": test_input}),
        )

        for array in ("a", "b"):
            client.put_object(
                Bucket="test-bucket",
                Key=f"array_{array}.bin",
                Body=np.asarray(test_input[array]).tobytes(),
            )

        fsspec.config.conf["s3"] = dict(endpoint_url=moto_server)
        yield "s3://test-bucket"
    finally:
        server.stop()
        fsspec.config.conf = current_conf
        os.environ.pop("AWS_ACCESS_KEY_ID")
        os.environ.pop("AWS_SECRET_ACCESS_KEY")
        os.environ.pop("AWS_DEFAULT_REGION")


@pytest.fixture()
def test_http_server(free_port):
    """Start a local HTTP server for testing that always returns `test_input`."""
    import http.server
    import socketserver
    import threading

    import requests

    class Handler(http.server.SimpleHTTPRequestHandler):
        def do_GET(self):
            if "/foo.json" == self.path:
                bytes = json.dumps({"inputs": test_input}).encode("utf-8")
            elif "/array_a.bin" == self.path:
                bytes = np.asarray(test_input["a"]).tobytes()
            elif "/array_b.bin" == self.path:
                bytes = np.asarray(test_input["b"]).tobytes()
            else:
                raise ValueError(f"No such file {self.path}")
            self.send_response(200)
            self.end_headers()
            self.wfile.write(bytes)

    httpd = socketserver.TCPServer(("127.0.0.1", free_port), Handler)

    def run_server():
        httpd.serve_forever()

    server_thread = threading.Thread(target=run_server, daemon=True)
    server_thread.start()

    try:
        # wait for server to start
        while True:
            res = requests.get(f"http://localhost:{free_port}/foo.json")
            if res.status_code == 200:
                break

        yield f"http://localhost:{free_port}"
    finally:
        httpd.shutdown()
        server_thread.join()


@pytest.fixture
def cli():
    new_cmd = copy.deepcopy(cli_cmd)
    _add_user_commands_to_cli(new_cmd, out_stream=None)
    return new_cmd


def test_invocation_no_args_prints_usage(cli, cli_runner):
    result = cli_runner.invoke(cli, env={"TERM": "dumb"})
    assert "Usage: tesseract-runtime" in result.stdout


def test_openapi_schema_command(cli, cli_runner):
    result = cli_runner.invoke(cli, ["openapi-schema"])
    assert result.exit_code == 0, result.stderr
    assert '"openapi":' in result.stdout


def test_apidoc_serves_docs_until_interrupted(free_port):
    """`apidoc` serves /docs in the foreground until Ctrl+C."""
    if os.name == "nt":
        # Ctrl+C cannot be sent to a single process on Windows, but Ctrl+Break
        # can, to a process group of its own.
        popen_kwargs = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
        interrupt = signal.CTRL_BREAK_EVENT
    else:
        popen_kwargs = {}
        interrupt = signal.SIGINT

    # A file rather than a pipe, so an undrained pipe cannot block the server
    with tempfile.TemporaryFile() as log:

        def output():
            log.seek(0)
            return log.read().decode(errors="replace")

        proc = subprocess.Popen(
            ["tesseract-runtime", "apidoc", "--no-browser", "--port", str(free_port)],
            stdout=log,
            stderr=subprocess.STDOUT,
            **popen_kwargs,
        )
        try:
            deadline = time.monotonic() + 30
            while True:
                assert proc.poll() is None, f"apidoc exited early:\n{output()}"
                assert time.monotonic() < deadline, f"apidoc not up:\n{output()}"
                match = re.search(
                    r"Serving OpenAPI docs for Tesseract .* at (\S+/docs)", output()
                )
                if match:
                    try:
                        docs = requests.get(match.group(1), timeout=1)
                        break
                    except (
                        requests.exceptions.ConnectionError,
                        requests.exceptions.Timeout,
                    ):
                        pass
                time.sleep(0.1)

            url = match.group(1)
            assert url == f"http://127.0.0.1:{free_port}/docs"
            assert docs.status_code == 200
            assert docs.headers["content-type"].startswith("text/html")
            assert "Press Ctrl+C to stop" in output()
            schema = requests.get(url.replace("/docs", "/openapi.json"), timeout=5)
            assert "/apply" in schema.json()["paths"]

            proc.send_signal(interrupt)
            returncode = proc.wait(timeout=30)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()

        assert "Finished server process" in output(), output()
        if os.name != "nt":
            # Windows reports a process ended by Ctrl+Break as such, whatever
            # it does on the way out.
            assert returncode == 0, output()
        with pytest.raises(requests.exceptions.ConnectionError):
            requests.get(url, timeout=1)


def test_abstract_eval_command(cli, cli_runner):
    input_shape = {"dtype": "float32", "shape": [4]}
    result = cli_runner.invoke(
        cli,
        [
            "abstract-eval",
            json.dumps({"inputs": {"a": input_shape, "b": input_shape}}),
        ],
        catch_exceptions=False,
    )
    assert result.exit_code == 0, result.stderr
    json_out = json.loads(result.stdout)
    assert {"result": {"shape": [4], "dtype": "float32"}} == json_out


def test_apply_command(cli, cli_runner, dummy_tesseract_module):
    inputs = dummy_tesseract_module.InputSchema(**test_input).model_dump_json(
        context={"array_encoding": "base64"}
    )
    inputs = json.loads(inputs)
    inputs = {"inputs": inputs}
    result = cli_runner.invoke(
        cli,
        ["apply", json.dumps(inputs)],
        catch_exceptions=False,
    )
    assert result.exit_code == 0, result.stderr
    test_input_val = dummy_tesseract_module.InputSchema.model_validate(test_input)
    expected = dummy_tesseract_module.apply(test_input_val).model_dump_json()
    assert json.loads(result.stdout) == json.loads(expected)


def test_apply_command_binref(cli, cli_runner, dummy_tesseract_module, tmpdir):
    # construct payload with absolute paths
    test_input_absolute = deepcopy(test_input_binref)
    test_input_absolute["a"]["data"]["buffer"] = str(tmpdir / "data.bin")
    test_input_absolute["b"]["data"]["buffer"] = str(tmpdir / "data.bin:24")

    # write array to current tempdir so that we can read from here
    with open(tmpdir / "data.bin", "wb") as fi:
        fi.write(np.asarray(test_input["a"]).tobytes())
        fi.write(np.asarray(test_input["b"]).tobytes())

    result = cli_runner.invoke(
        cli,
        ["apply", json.dumps({"inputs": test_input_absolute})],
        catch_exceptions=False,
    )
    assert result.exit_code == 0, result.stderr
    test_input_val = dummy_tesseract_module.InputSchema.model_validate(test_input)
    expected = dummy_tesseract_module.apply(test_input_val).model_dump_json()
    assert json.loads(result.stdout) == json.loads(expected)

    result = cli_runner.invoke(
        cli,
        ["apply", json.dumps({"inputs": test_input_binref})],
        catch_exceptions=False,
    )
    assert result.exit_code == 2
    assert "validation error" in result.stderr
    assert "Failed to decode array buffer (binref encoding)" in result.stderr


def test_apply_command_noenv(cli, cli_runner, dummy_tesseract_module, monkeypatch):
    monkeypatch.delenv("TESSERACT_API_PATH", raising=False)
    assert "TESSERACT_API_PATH" not in os.environ
    inputs = dummy_tesseract_module.InputSchema(**test_input).model_dump_json(
        context={"array_encoding": "base64"}
    )
    inputs = json.loads(inputs)
    inputs = {"inputs": inputs}
    result = cli_runner.invoke(
        cli,
        ["apply", json.dumps(inputs)],
        catch_exceptions=False,
    )
    assert result.exit_code == 0, result.stderr
    test_input_val = dummy_tesseract_module.InputSchema.model_validate(test_input)
    expected = dummy_tesseract_module.apply(test_input_val).model_dump_json()
    assert json.loads(result.stdout) == json.loads(expected)


@pytest.mark.parametrize("position", ["before_command", "after_command"])
@pytest.mark.parametrize("input_format", ["json", "json+base64", "json+binref"])
def test_input_vals_from_local_file(
    cli, cli_runner, tmpdir, dummy_tesseract_module, input_format, position
):
    """Test the apply command with input arguments from a local file."""
    container = input_format.split("+")[-1]

    a_file = tmpdir / f"a.{container}"
    inputs = {"inputs": dummy_tesseract_module.InputSchema(**test_input)}
    input_bytes = output_to_bytes(inputs, input_format, base_dir=Path(tmpdir))

    if input_format == "json+binref":
        # Make sure a binref file is created
        assert list(Path(tmpdir).glob("*.bin")) != []

    with open(a_file, "wb") as f:
        f.write(input_bytes)

    args = (
        ["--input-path", tmpdir, "apply", f"@{a_file}"]
        if position == "before_command"
        else ["apply", f"@{a_file}", "--input-path", tmpdir]
    )
    result = cli_runner.invoke(cli, args, catch_exceptions=False)
    assert result.exit_code == 0, result.stderr

    result = result.stdout

    test_input_val = dummy_tesseract_module.InputSchema.model_validate(test_input)
    expected = dummy_tesseract_module.apply(test_input_val).model_dump_json()
    assert json.loads(result) == json.loads(expected)


@pytest.mark.parametrize("position", ["before_command", "after_command"])
@pytest.mark.parametrize("form", ["separate", "equals"])
def test_input_path_known_before_api_import(monkeypatch, tmpdir, form, position):
    """Required files resolve against --input-path in either spelling and position."""
    from tesseract_core.runtime.cli import _configure_required_file_load
    from tesseract_core.runtime.config import get_config, override_config

    args = (
        ["--input-path", str(tmpdir)]
        if form == "separate"
        else [f"--input-path={tmpdir}"]
    )
    argv = (
        [*args, "apply", "{}"]
        if position == "before_command"
        else ["apply", "{}", *args]
    )
    monkeypatch.setattr(sys, "argv", ["tesseract-runtime", *argv])
    with override_config():
        _configure_required_file_load()
        assert Path(get_config().input_path) == Path(tmpdir)


def test_input_path_without_value(monkeypatch):
    from tesseract_core.runtime.cli import _configure_required_file_load

    monkeypatch.setattr(sys, "argv", ["tesseract-runtime", "--input-path"])
    with pytest.raises(ValueError, match="No input path provided"):
        _configure_required_file_load()


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        (
            ["--gpu-transport", "cuda_ipc", "--gpu-transport", "nixl"],
            ("cuda_ipc", "nixl"),
        ),
        (["--gpu-transport", "cuda_ipc,nixl"], ("cuda_ipc", "nixl")),
        (["--gpu-transport", "none"], ()),
    ],
)
@pytest.mark.parametrize("position", ["before_command", "after_command"])
def test_gpu_transport_option(cli, cli_runner, args, expected, position):
    """--gpu-transport can be repeated or take commas, before or after the command."""
    from tesseract_core.runtime.config import get_config, override_config

    argv = [*args, "check"] if position == "before_command" else ["check", *args]
    with override_config():
        result = cli_runner.invoke(cli, argv)
        assert result.exit_code == 0, result.stderr
        assert get_config().gpu_transport == expected


@pytest.mark.parametrize(
    "args",
    [
        ["--gpu-transport", "none", "--gpu-transport", "nixl"],
        ["--gpu-transport", "none,nixl"],
    ],
)
def test_gpu_transport_option_rejects_none_with_others(cli, cli_runner, args):
    from tesseract_core.runtime.config import override_config

    with override_config():
        result = cli_runner.invoke(cli, [*args, "check"])
        assert result.exit_code == 2
        assert "cannot be combined" in result.stderr


def test_absent_gpu_transport_option_keeps_environment(monkeypatch):
    from tesseract_core.runtime.cli import _apply_global_options
    from tesseract_core.runtime.config import get_config, override_config

    monkeypatch.setenv("TESSERACT_GPU_TRANSPORT", "cuda_ipc")
    monkeypatch.setattr(sys, "argv", ["tesseract-runtime", "serve"])
    with override_config():
        _apply_global_options()
        assert get_config().gpu_transport == ("cuda_ipc",)


def test_options_after_command_seen_before_api_import(monkeypatch):
    """The debugger is attached before typer runs, so must see options after the command."""
    from tesseract_core.runtime.cli import _apply_global_options
    from tesseract_core.runtime.config import get_config, override_config

    argv = ["apply", "{}", "--debug", "--debugpy-port=1234", "--profiling"]
    monkeypatch.setattr(sys, "argv", ["tesseract-runtime", *argv])
    with override_config():
        _apply_global_options()
        config = get_config()
        assert (config.debug, config.debugpy_port, config.profiling) == (
            True,
            1234,
            True,
        )


def test_option_after_command_wins(cli, cli_runner, dummy_tesseract_module):
    """Given both before and after the command, the last option wins."""
    result = cli_runner.invoke(
        cli,
        [
            "--output-format",
            "json",
            "apply",
            json.dumps({"inputs": test_input}),
            "--output-format",
            "json+base64",
        ],
        catch_exceptions=False,
    )
    assert result.exit_code == 0, result.stderr
    test_input_val = dummy_tesseract_module.InputSchema.model_validate(test_input)
    expected = dummy_tesseract_module.apply(test_input_val)
    assert json.loads(result.stdout) == json.loads(
        output_to_bytes(expected, "json+base64")
    )


def test_command_options_are_not_config_options(monkeypatch):
    """--input-paths (check-gradients) is not read as --input-path."""
    from tesseract_core.runtime.cli import _apply_global_options
    from tesseract_core.runtime.config import get_config, override_config

    monkeypatch.setattr(
        sys,
        "argv",
        ["tesseract-runtime", "check-gradients", "{}", "--input-paths", "a"],
    )
    with override_config():
        _apply_global_options()
        assert get_config().input_path == "."


def test_command_option_missing_its_value_fails_loudly(cli, cli_runner):
    """A config option where a command option's value belongs leaves it without one."""
    result = cli_runner.invoke(
        cli, ["serve", "--host", "--debug"], env={"TERM": "dumb", "COLUMNS": "1000"}
    )
    assert result.exit_code == 2
    assert "Option '--host' requires an argument" in result.stderr


def test_no_command_option_shares_a_config_option_name(cli):
    """No command option can share a config option's name.

    Config options are taken from anywhere, so the command would never see it.
    """
    group = typer.main.get_command(cli)
    ctx = group.make_context("tesseract-runtime", [], resilient_parsing=True)
    config_options = {
        opt
        for param in group.get_params(ctx)
        if param.name in CONFIG_FIELDS
        for opt in (*param.opts, *param.secondary_opts)
    }
    for name, command in group.commands.items():
        command_options = {
            opt
            for param in command.get_params(ctx)
            for opt in (*param.opts, *param.secondary_opts)
        }
        clashes = (command_options & config_options) - {"-h", "--help"}
        assert not clashes, f"{name} redefines config options {clashes}"


def test_unknown_option_before_command(cli, cli_runner):
    """Reported as an option, not as an unknown command.

    Guards RuntimeTyperGroup.resolve_command: click alone reports
    "No such command '--output-pat'".
    """
    result = cli_runner.invoke(
        cli,
        ["--output-pat", "x", "apply", "{}"],
        env={"TERM": "dumb", "COLUMNS": "1000"},
    )
    assert result.exit_code == 2
    assert "No such option: --output-pat" in result.stderr
    assert "--output-path" in result.stderr


def test_option_after_command_without_value(cli, cli_runner):
    """A trailing option without its value must not take the command name as value."""
    result = cli_runner.invoke(cli, ["apply", "{}", "--output-path"])
    assert result.exit_code == 2
    assert "requires an argument" in result.stderr


@pytest.mark.parametrize("position", ["before_command", "after_command"])
@pytest.mark.parametrize("output_format", ["json", "json+base64", "json+binref"])
def test_outputs_to_local_file(
    cli, cli_runner, tmpdir, dummy_tesseract_module, output_format, position
):
    """Test the apply command writing outputs to a local file."""
    tmpdir = Path(tmpdir)
    container = output_format.split("+")[0]
    options = [
        "--output-path",
        tmpdir,
        f"--output-format={output_format}",
        "--output-file",
        f"results.{container}",
    ]
    command = ["apply", json.dumps({"inputs": test_input})]
    result = cli_runner.invoke(
        cli,
        [*options, *command] if position == "before_command" else [*command, *options],
        catch_exceptions=False,
    )
    assert result.exit_code == 0, result.stderr

    test_input_val = dummy_tesseract_module.InputSchema.model_validate(test_input)

    load_bytes = lambda x, fmt: json.loads(x.decode("utf-8"))

    expected = dummy_tesseract_module.apply(test_input_val)
    expected = output_to_bytes(expected, output_format, base_dir=tmpdir)
    expected = load_bytes(expected, output_format)

    outfile = tmpdir / f"results.{container}"

    with open(outfile, "rb") as f:
        result = load_bytes(f.read(), output_format)

    def _replace_binref_paths(obj):
        # Replace binref paths with a placeholder so they can be compared
        if isinstance(obj, dict):
            if (
                obj.get("object_type") == "array"
                and obj["data"]["encoding"] == "binref"
            ):
                obj["data"]["buffer"] = "path/to/binref.bin"
                return obj
            return {k: _replace_binref_paths(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [_replace_binref_paths(x) for x in obj]
        return obj

    expected = _replace_binref_paths(expected)
    result = _replace_binref_paths(result)

    if container == "json":
        assert result == expected
    else:
        # Unreachable
        raise AssertionError(f"Unexpected output format: {output_format}")


@pytest.mark.parametrize("via_env", [True, False], ids=["env", "cli_flag"])
def test_apply_command_binref_lz4(
    cli, cli_runner, tmpdir, dummy_tesseract_module, via_env
):
    """Test that binref lz4 compression works when set via env var or CLI flag."""
    tmpdir = Path(tmpdir)
    args = [
        "--output-path",
        tmpdir,
        "--output-format",
        "json+binref",
    ]
    if not via_env:
        args += ["--compression", "lz4"]
    args += ["apply", json.dumps({"inputs": test_input})]

    result = cli_runner.invoke(
        cli,
        args,
        env={"TESSERACT_COMPRESSION": "lz4"} if via_env else {},
        catch_exceptions=False,
    )
    assert result.exit_code == 0, result.stderr

    output = json.loads(result.stdout)
    # Verify compression metadata is present on array fields
    for field in dummy_tesseract_module.OutputSchema.model_fields:
        val = output[field]
        if isinstance(val, dict) and val.get("object_type") == "array":
            assert val["data"]["encoding"] == "binref"
            assert val["data"]["compression"] == "lz4"
            # compressed_size is now embedded in the buffer spec as path:offset:compressed_size
            assert val["data"]["buffer"].count(":") == 2

    # Verify the data roundtrips correctly
    test_input_val = dummy_tesseract_module.InputSchema.model_validate(test_input)
    expected = dummy_tesseract_module.apply(test_input_val)
    roundtrip = dummy_tesseract_module.OutputSchema.model_validate_json(
        result.stdout, context={"base_dir": tmpdir}
    )
    for field in expected.model_fields:
        assert np.array_equal(getattr(roundtrip, field), getattr(expected, field))


@pytest.mark.parametrize(
    "test_server",
    [
        "test_s3_server",
        "test_http_server",
    ],
)
def test_input_vals_from_network(
    cli, cli_runner, dummy_tesseract_module, test_server, request
):
    """Test the apply command with input arguments from a remote JSON file."""
    server_path = request.getfixturevalue(test_server)

    result = cli_runner.invoke(
        cli,
        ["apply", f"@{server_path}/foo.json"],
        catch_exceptions=False,
    )
    assert result.exit_code == 0, result.stderr

    test_input_val = dummy_tesseract_module.InputSchema.model_validate(test_input)
    expected = dummy_tesseract_module.apply(test_input_val).model_dump_json()
    assert json.loads(result.stdout) == json.loads(expected)


@pytest.mark.parametrize(
    "test_server",
    [
        "test_s3_server",
        "test_http_server",
    ],
)
def test_input_vals_from_network_binref(
    cli, cli_runner, dummy_tesseract_module, test_server, request
):
    """Test the apply command with input arguments from a remote JSON file."""
    server_path = request.getfixturevalue(test_server)

    # construct payload with networks paths
    test_input_network = deepcopy(test_input_binref)
    test_input_network["a"]["data"]["buffer"] = f"{server_path}/array_a.bin"
    test_input_network["b"]["data"]["buffer"] = f"{server_path}/array_b.bin"

    result = cli_runner.invoke(
        cli,
        ["apply", json.dumps({"inputs": test_input_network})],
        catch_exceptions=False,
    )
    assert result.exit_code == 0, result.stderr

    test_input_val = dummy_tesseract_module.InputSchema.model_validate(test_input)
    expected = dummy_tesseract_module.apply(test_input_val).model_dump_json()
    assert json.loads(result.stdout) == json.loads(expected)


def test_help_contains_docstring(cli, cli_runner):
    summary = "Multiplies a vector `a` by `s`, and sums the result to `b`."
    result = cli_runner.invoke(cli, ["apply", "--help"], catch_exceptions=False)
    assert result.exit_code == 0, result.stderr
    assert summary in result.stdout


def test_optional_arguments_stay_optional_in_cli(
    cli, cli_runner, dummy_tesseract_module
):
    test_input_missing = {"a": [1.0, 2.0, 3.0], "b": [1, 1, 1]}
    result = cli_runner.invoke(
        cli,
        [
            "apply",
            json.dumps({"inputs": test_input_missing}),
        ],
        catch_exceptions=False,
    )
    assert result.exit_code == 0, result.stderr

    test_input_val = dummy_tesseract_module.InputSchema.model_validate(
        test_input_missing
    )
    expected = dummy_tesseract_module.apply(test_input_val).model_dump_json()
    assert json.loads(result.stdout) == json.loads(expected)


def test_apply_reports_malformed_json(cli, cli_runner):
    result = cli_runner.invoke(cli, ["apply", '{"inputs": {"a": [1, 2'])
    assert result.exit_code == 2
    assert "Could not parse payload as JSON" in result.stderr
    assert "Traceback" not in result.stderr


def test_apply_fails_if_required_args_missing(cli, cli_runner):
    result = cli_runner.invoke(cli, ["apply", json.dumps({"inputs": {"a": [1, 2, 3]}})])
    assert result.exit_code == 2
    assert "inputs.b: Missing required field" in result.stderr


def test_apply_reports_invalid_inputs_as_plain_lines(cli, cli_runner):
    payload = {"inputs": {"a": [1, 2, 3], "b": "not an array", "c": 1}}
    result = cli_runner.invoke(cli, ["apply", json.dumps(payload)])
    assert result.exit_code == 2
    lines = result.stderr.strip().splitlines()
    assert lines[0] == "Invalid inputs (2 validation errors):"
    assert lines[1].startswith("  inputs.b: ")
    assert (
        lines[2] == "  inputs.c: Unexpected field (expected one of: a, b, s, normalize)"
    )
    assert len(lines) == 3
    # Neither a usage hint nor the rejected value itself
    assert "Usage:" not in result.stderr
    assert "not an array" not in result.stderr


def test_stdout_redirect_cli():
    """Ensure that stdout is redirected to stderr during normal Python execution."""
    import tesseract_core.runtime.cli

    # Use subprocess to ensure that CLI entrypoint is used
    result = subprocess.run(
        [sys.executable, tesseract_core.runtime.cli.__file__, "--help"],
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout == b""
    assert "Usage:" in result.stderr.decode("utf-8", errors="replace")


@pytest.mark.parametrize("target", ["file", "stderr"])
def test_stdout_redirect_subprocess(tmpdir, target):
    """Ensure that stdout is redirected to stderr / files even in non-Python subprocesses."""
    if target == "file":
        target_stream = "f"
    else:
        target_stream = "sys.stderr"

    testscript = [
        # Print messages that signify where the output is supposed to go
        "import os",
        "import sys",
        "from tesseract_core.runtime.core import redirect_fd",
        "print('stdout', file=sys.stdout)",
        "print('stderr', file=sys.stderr)",
        f"with open(r\"{tmpdir / 'test_output.log'}\", 'w') as f:",
        f"  with redirect_fd(sys.stdout, {target_stream}) as orig_stdout:",
        "    os.system('echo stderr')",
        "    print('stderr', file=sys.stdout)",
        "    print('stderr', file=sys.stderr)",
        "    print('stdout', file=orig_stdout)",
        "os.system('echo stdout')",
        "print('stdout', file=sys.stdout)",
        "print('stderr', file=sys.stderr)",
    ]
    testscript_path = tmpdir / "testscript.py"
    with open(testscript_path, "w") as f:
        f.write("\n".join(testscript))

    # Use subprocess since pytest messes with stdout/stderr
    result = subprocess.run(
        [sys.executable, "-W", "ignore", testscript_path],
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, (result.stdout, result.stderr)
    stdout = result.stdout.replace(b"\r\n", b"\n")
    stderr = result.stderr.replace(b"\r\n", b"\n")
    assert stdout == b"stdout\n" * 4

    if target == "file":
        assert stderr == b"stderr\n" * 3
        # Find the log file
        log_file = tmpdir / "test_output.log"
        with open(log_file, "rb") as f:
            log_content = f.read()
        assert log_content.replace(b"\r\n", b"\n") == b"stderr\n" * 2
    else:
        assert stderr == b"stderr\n" * 5


def test_suggestion_on_misspelled_command(cli, cli_runner):
    result = cli_runner.invoke(cli, ["aply"], catch_exceptions=False)
    assert result.exit_code == 2, result.stdout
    assert "No such command 'aply'." in result.stderr
    assert "Did you mean 'apply'?" in result.stderr
    assert result.stderr.count("Did you mean") == 1, result.stderr

    result = cli_runner.invoke(cli, ["applecomputersinc"], catch_exceptions=False)
    assert result.exit_code == 2, result.stdout
    assert "No such command 'applecomputersinc'." in result.stderr
    assert "Did you mean" not in result.stderr


def test_check(cli, cli_runner, dummy_tesseract_package):
    from tesseract_core.runtime.config import update_config

    tesseract_api_file = Path(dummy_tesseract_package) / "tesseract_api.py"
    update_config(api_path=tesseract_api_file)
    result = cli_runner.invoke(cli, ["check"], catch_exceptions=True)
    assert result.exit_code == 0, result.stderr
    assert "check successful" in result.stdout

    api_file_bad_syntax = Path(dummy_tesseract_package) / "tesseract_api_bad_syntax.py"
    with open(api_file_bad_syntax, "w") as f:
        f.write("bad-syntax=1")

    update_config(api_path=api_file_bad_syntax)
    result = cli_runner.invoke(cli, ["check"], catch_exceptions=True)
    assert result.exit_code == 1, result.stderr
    assert "Could not load module" in result.exception.args[0]
    full_traceback = "".join(traceback.format_exception(*result.exc_info))
    assert "SyntaxError" in full_traceback

    # Write new file for each case instead of overwriting same file to avoid caching issues
    api_file_bad_import = Path(dummy_tesseract_package) / "tesseract_api_bad_import.py"
    with open(api_file_bad_import, "w") as f:
        f.write("import non_existent_module")

    update_config(api_path=api_file_bad_import)
    result = cli_runner.invoke(cli, ["check"], catch_exceptions=True)
    assert result.exit_code == 1, result.stderr
    assert "Could not load module" in result.exception.args[0]
    full_traceback = "".join(traceback.format_exception(*result.exc_info))
    assert "ModuleNotFoundError" in full_traceback

    with open(tesseract_api_file) as f:
        tesseract_api_code = f.read()

    # check if error is raised if schemas or required endpoints are missing
    for schema_or_endpoint in ("InputSchema", "OutputSchema", "apply"):
        invalid_code = tesseract_api_code.replace(
            f"{schema_or_endpoint}", f"{schema_or_endpoint}_hide"
        )
        api_file_missing_schema_or_endpoint = (
            Path(dummy_tesseract_package)
            / f"tesseract_api_missing_{schema_or_endpoint.lower()}.py"
        )
        with open(api_file_missing_schema_or_endpoint, "w") as f:
            f.write(invalid_code)
        update_config(api_path=api_file_missing_schema_or_endpoint)
        result = cli_runner.invoke(cli, ["check"], catch_exceptions=True)
        assert result.exit_code == 1, result.stderr
        full_traceback = "".join(traceback.format_exception(*result.exc_info))
        assert (
            f"{schema_or_endpoint} is not defined in Tesseract API module"
            in result.exception.args[0]
        )

    # check if error is raised for schemas with unsupported parent class
    for schema_name in ("InputSchema", "OutputSchema"):
        invalid_code = tesseract_api_code.replace(
            f"{schema_name}(BaseModel)", f"{schema_name}(tuple)"
        )
        api_file_bad_parent_class = (
            Path(dummy_tesseract_package)
            / f"tesseract_api_bad_{schema_name.lower()}_parent_class.py"
        )
        with open(api_file_bad_parent_class, "w") as f:
            f.write(invalid_code)
        update_config(api_path=api_file_bad_parent_class)
        result = cli_runner.invoke(cli, ["check"], catch_exceptions=True)
        assert result.exit_code == 1, result.stderr
        full_traceback = "".join(traceback.format_exception(*result.exc_info))
        assert (
            f"{schema_name} is not a subclass of pydantic.BaseModel"
            in result.exception.args[0]
        )


def test_parse_eps_for():
    from tesseract_core.runtime.cli import _parse_eps_for

    assert _parse_eps_for(["a=1e-3", "b=2e-6"]) == {"a": 1e-3, "b": 2e-6}


@pytest.mark.parametrize(
    "bad_value",
    [
        "noseparator",
        "=1e-4",
        "a=notanumber",
    ],
)
def test_parse_eps_for_rejects_malformed(bad_value):
    from tesseract_core.runtime.cli import BadParameter, _parse_eps_for

    with pytest.raises(BadParameter):
        _parse_eps_for([bad_value])


def test_check_gradients_eps_for(cli, cli_runner):
    """--eps-for applies a per-input step through the CLI to the core check.

    The dummy Tesseract's ``jvp``/``vjp`` endpoints deliberately return zeros,
    so this pins to ``jacobian`` (which is correct) to assert that a per-input
    step wired through the CLI still produces a passing check.
    """
    result = cli_runner.invoke(
        cli,
        [
            "check-gradients",
            json.dumps({"inputs": test_input}),
            "--endpoints",
            "jacobian",
            "--eps-for",
            "a=1e-3",
            "--no-show-progress",
            "--seed",
            "0",
        ],
        catch_exceptions=False,
    )
    assert result.exit_code == 0, result.stderr
    assert "Gradient check for jacobian passed" in result.stdout


def test_check_gradients_eps_for_unknown_path(cli, cli_runner):
    """A --eps-for path that is not being checked is reported, not silently ignored."""
    result = cli_runner.invoke(
        cli,
        [
            "check-gradients",
            json.dumps({"inputs": test_input}),
            "--endpoints",
            "jacobian",
            "--eps-for",
            "does.not.exist=1e-3",
            "--no-show-progress",
            "--seed",
            "0",
        ],
        catch_exceptions=True,
    )
    assert result.exit_code != 0
    assert "does.not.exist" in str(result.exception)


def test_start_debug_server_blocks_until_client(monkeypatch):
    """One-shot commands must block until a debugger attaches.

    We fake the ``debugpy`` module so ``wait_for_client`` blocks on an event we
    control, then assert that ``_start_debug_server`` only returns once a
    (fake) client has "attached".
    """
    import threading
    import types

    from tesseract_core.runtime import cli

    attached = threading.Event()
    calls = {}

    fake_debugpy = types.SimpleNamespace()
    fake_debugpy.listen = lambda addr: calls.setdefault("listen", addr)
    fake_debugpy.wait_for_client = attached.wait
    monkeypatch.setitem(sys.modules, "debugpy", fake_debugpy)

    returned = threading.Event()

    def run():
        cli._start_debug_server(wait_for_client=True, host="127.0.0.1", port=12345)
        returned.set()

    server_thread = threading.Thread(target=run, daemon=True)
    server_thread.start()

    # The server should be listening but blocked, since no client has attached.
    server_thread.join(timeout=1.0)
    assert calls["listen"] == ("127.0.0.1", 12345)
    assert not returned.is_set(), "Debug server returned before a client attached"

    # Simulate a debugger attaching; the call should now return promptly.
    attached.set()
    server_thread.join(timeout=5.0)
    assert returned.is_set(), "Debug server did not return after a client attached"


def test_start_debug_server_no_wait(monkeypatch):
    """The ``serve`` code path listens but does not block on a client."""
    import types

    from tesseract_core.runtime import cli

    calls = {"wait": 0}

    def wait_for_client():
        calls["wait"] += 1

    fake_debugpy = types.SimpleNamespace()
    fake_debugpy.listen = lambda addr: calls.setdefault("listen", addr)
    fake_debugpy.wait_for_client = wait_for_client
    monkeypatch.setitem(sys.modules, "debugpy", fake_debugpy)

    cli._start_debug_server(wait_for_client=False, host="127.0.0.1", port=12345)

    assert calls["listen"] == ("127.0.0.1", 12345)
    assert calls["wait"] == 0, "Debug server blocked on a client when it should not"


def _fake_debugpy(monkeypatch, calls):
    import types

    fake = types.SimpleNamespace()
    fake.listen = lambda addr: calls.setdefault("listen", addr)
    fake.wait_for_client = lambda: None
    monkeypatch.setitem(sys.modules, "debugpy", fake)
    return fake


def test_debug_server_binds_and_reports_given_address(monkeypatch, capsys):
    """Host and port are arguments so several Tesseracts can be debugged at once."""
    from tesseract_core.runtime import cli

    calls = {}
    _fake_debugpy(monkeypatch, calls)

    cli._start_debug_server(wait_for_client=False, host="127.0.0.1", port=54321)

    assert calls["listen"] == ("127.0.0.1", 54321)
    # The bound address must be reported, or it cannot be attached to
    assert "127.0.0.1:54321" in capsys.readouterr().err


@pytest.mark.parametrize(
    "error_msg",
    [
        "error retrieving adapter endpoints: Expecting value: line 1 column 1 (char 0)",
        "timed out waiting for adapter to connect",
    ],
)
def test_start_debug_server_retries_transient_adapter_errors(
    monkeypatch, capsys, error_msg
):
    """Transient debugpy adapter startup failures should be retried."""
    import types

    from tesseract_core.runtime import cli

    attempts = []

    def listen(addr):
        attempts.append(addr)
        if len(attempts) < 2:
            raise RuntimeError(error_msg)

    fake = types.SimpleNamespace(listen=listen, wait_for_client=lambda: None)
    monkeypatch.setitem(sys.modules, "debugpy", fake)
    monkeypatch.setattr(cli.time, "sleep", lambda _: None)

    cli._start_debug_server(wait_for_client=False, host="127.0.0.1", port=54321)

    assert len(attempts) == 2
    assert "127.0.0.1:54321" in capsys.readouterr().err


def test_start_debug_server_reraises_after_exhausting_retries(monkeypatch):
    """Persistent transient adapter failures must re-raise after max attempts."""
    import types

    from tesseract_core.runtime import cli

    attempts = 0

    def listen(_addr):
        nonlocal attempts
        attempts += 1
        raise RuntimeError(
            "error retrieving adapter endpoints: Expecting value: line 1 column 1 (char 0)"
        )

    fake = types.SimpleNamespace(listen=listen, wait_for_client=lambda: None)
    monkeypatch.setitem(sys.modules, "debugpy", fake)
    monkeypatch.setattr(cli.time, "sleep", lambda _: None)

    with pytest.raises(RuntimeError, match="error retrieving adapter endpoints"):
        cli._start_debug_server(wait_for_client=False, host="127.0.0.1", port=54321)

    assert attempts == cli._DEBUGPY_LISTEN_ATTEMPTS


@pytest.mark.parametrize(
    "error_msg",
    [
        "Can't listen for client connections: [Errno 98] Address already in use",
        "",
    ],
)
def test_start_debug_server_does_not_retry_non_transient_errors(monkeypatch, error_msg):
    """Non-transient errors (such as port conflicts) must fail immediately."""
    import types

    from tesseract_core.runtime import cli

    attempts = 0

    def listen(_addr):
        nonlocal attempts
        attempts += 1
        raise RuntimeError(error_msg)

    fake = types.SimpleNamespace(listen=listen, wait_for_client=lambda: None)
    monkeypatch.setitem(sys.modules, "debugpy", fake)
    monkeypatch.setattr(cli.time, "sleep", lambda _: None)

    with pytest.raises(RuntimeError):
        cli._start_debug_server(wait_for_client=False, host="127.0.0.1", port=54321)

    assert attempts == 1


def test_debug_server_defaults_to_loopback():
    """A debugger is unauthenticated code execution, so default to loopback.

    Containers need all interfaces for their port mapping to reach the listener,
    and set that explicitly; nothing else should have to opt out of exposing a
    debugger on every interface of the machine it runs on.
    """
    from tesseract_core.runtime.config import get_config, update_config

    update_config(debug=True)
    config = get_config()

    assert (config.debugpy_host, config.debugpy_port) == ("127.0.0.1", 5678)


def test_debugpy_port_from_env_var(monkeypatch):
    from tesseract_core.runtime.config import get_config, update_config

    monkeypatch.setenv("TESSERACT_DEBUGPY_PORT", "45678")
    monkeypatch.setenv("TESSERACT_DEBUGPY_HOST", "127.0.0.1")
    update_config()

    config = get_config()
    assert (config.debugpy_host, config.debugpy_port) == ("127.0.0.1", 45678)


def test_local_module(cli, cli_runner, dummy_tesseract_package):
    """Ensure that a .py file next to tesseract_api.py can be imported."""
    from tesseract_core.runtime.config import update_config

    tesseract_api_file = Path(dummy_tesseract_package) / "tesseract_api.py"
    with open(tesseract_api_file, "a") as f:
        f.write("\nimport foo")

    foo_file = Path(dummy_tesseract_package) / "foo.py"
    with open(foo_file, "w") as f:
        f.write("print('hey!')")

    update_config(api_path=tesseract_api_file)
    result = cli_runner.invoke(cli, ["check"], catch_exceptions=True)
    assert result.exit_code == 0, result.stderr
    assert "check successful" in result.stdout
    assert "hey!" in result.stdout


def test_pythonpath_propagates_to_subprocesses(dummy_tesseract_package):
    """Ensure PYTHONPATH is set so subprocesses can import local modules.

    This e.g. is important for multiprocessing use cases where worker processes
    need to import functions from modules next to tesseract_api.py.
    See https://github.com/pasteurlabs/tesseract-core/issues/356
    """
    tesseract_api_file = Path(dummy_tesseract_package) / "tesseract_api.py"

    # Create a helper module that will be imported by the subprocess
    helper_file = Path(dummy_tesseract_package) / "helper_module.py"
    with open(helper_file, "w") as f:
        f.write("MAGIC_VALUE = 42\n")

    # Create a tesseract_api.py that spawns a subprocess to verify PYTHONPATH
    with open(tesseract_api_file, "w") as f:
        f.write("""\
import subprocess
import sys
from pydantic import BaseModel

class InputSchema(BaseModel):
    pass

class OutputSchema(BaseModel):
    value: int

def apply(inputs: InputSchema) -> OutputSchema:
    # Spawn a subprocess that tries to import the local helper module
    # This will fail if PYTHONPATH doesn't include the tesseract directory
    result = subprocess.run(
        [sys.executable, "-c", "import helper_module; print(helper_module.MAGIC_VALUE)"],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(f"Subprocess failed: {result.stderr}")
    return OutputSchema(value=int(result.stdout.strip()))
""")

    # Run the apply command via subprocess to simulate real CLI usage
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "tesseract_core.runtime.cli",
            "apply",
            '{"inputs": {}}',
        ],
        capture_output=True,
        text=True,
        env={**os.environ, "TESSERACT_API_PATH": str(tesseract_api_file)},
        check=False,
    )
    assert result.returncode == 0, f"CLI failed: {result.stderr}"
    output = json.loads(result.stdout)
    assert output["value"] == 42


@pytest.mark.parametrize("outer_pythonpath", [None, "/opt/elsewhere"])
def test_subprocesses_inherit_only_module_dir_on_pythonpath(
    dummy_tesseract_package, outer_pythonpath
):
    """Subprocesses must not inherit the runtime's sys.path via PYTHONPATH.

    See https://github.com/pasteurlabs/tesseract-core/issues/883
    """
    tesseract_api_file = Path(dummy_tesseract_package) / "tesseract_api.py"
    with open(tesseract_api_file, "w") as f:
        f.write("""\
import subprocess
import sys
from pydantic import BaseModel

class InputSchema(BaseModel):
    pass

class OutputSchema(BaseModel):
    child_pythonpath: str

def apply(inputs: InputSchema) -> OutputSchema:
    result = subprocess.run(
        [sys.executable, "-c", "import os; print(os.environ.get('PYTHONPATH', ''))"],
        capture_output=True,
        text=True,
        check=True,
    )
    return OutputSchema(child_pythonpath=result.stdout.strip())
""")

    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    if outer_pythonpath is not None:
        env["PYTHONPATH"] = outer_pythonpath

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "tesseract_core.runtime.cli",
            "apply",
            '{"inputs": {}}',
        ],
        capture_output=True,
        text=True,
        env={**env, "TESSERACT_API_PATH": str(tesseract_api_file)},
        check=False,
    )
    assert result.returncode == 0, f"CLI failed: {result.stderr}"

    expected = [str(tesseract_api_file.parent.resolve())]
    if outer_pythonpath is not None:
        expected.append(outer_pythonpath)
    child_pythonpath = json.loads(result.stdout)["child_pythonpath"]
    assert child_pythonpath.split(os.pathsep) == expected


def test_debug_flag_waits_for_debugger(dummy_tesseract_package):
    """`--debug` must attach the debugger before a one-shot command runs.

    The flag is parsed by Typer only after the Tesseract API is imported, so it
    has to be applied earlier for the debugger to start, as the environment
    variable already is.
    """
    import socket
    import time

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]

    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "tesseract_core.runtime.cli",
            "--debug",
            "--debugpy-port",
            str(port),
            "openapi-schema",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        env={
            **os.environ,
            "TESSERACT_API_PATH": str(dummy_tesseract_package / "tesseract_api.py"),
        },
    )
    try:
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            assert proc.poll() is None, "Command ran without waiting for a debugger"
            try:
                socket.create_connection(("127.0.0.1", port), timeout=0.5).close()
                break
            except OSError:
                time.sleep(0.2)
        else:
            pytest.fail(f"No debugger listening on port {port}")
    finally:
        proc.kill()
        proc.wait()


def test_command_help_is_the_commands_own(cli, cli_runner):
    """Guards RuntimeTyperGroup.parse_args: click alone shows the group's help."""
    result = cli_runner.invoke(
        cli, ["apply", "--help"], env={"TERM": "dumb", "COLUMNS": "1000"}
    )
    assert result.exit_code == 0, result.stderr
    assert "Usage: tesseract-runtime apply" in result.stdout


def test_command_help_lists_global_options(cli, cli_runner):
    """They may be given after the command, so its help shows them too.

    Guards RuntimeTyperGroup.get_command: click alone lists only the command's
    own options.
    """
    result = cli_runner.invoke(
        cli, ["apply", "--help"], env={"TERM": "dumb", "COLUMNS": "1000"}
    )
    assert result.exit_code == 0, result.stderr
    assert "Global options" in result.stdout
    assert "--output-format" in result.stdout


def test_help_after_a_global_option_after_the_command(cli, cli_runner):
    """Guards RuntimeTyperGroup.get_command: click alone fails with "No such option"."""
    result = cli_runner.invoke(
        cli,
        ["apply", "{}", "--output-path", "out", "--help"],
        env={"TERM": "dumb", "COLUMNS": "1000"},
    )
    assert result.exit_code == 0, result.stderr
    assert "Usage: tesseract-runtime apply" in result.stdout


def test_exit_when_parent_closes(monkeypatch):
    """The watcher kills uvicorn's workers and exits once its pipe closes.

    The SDK's orphan tests cover this end to end, but in a served Tesseract,
    where coverage can't see it. Here it runs in-process, with the exit and the
    workers faked.
    """
    exited = threading.Event()
    exit_codes = []
    killed = []

    def fake_exit(code):
        exit_codes.append(code)
        exited.set()

    class FakeWorker:
        def kill(self):
            killed.append(self)

    workers = [FakeWorker(), FakeWorker()]
    monkeypatch.setattr(runtime_cli.os, "_exit", fake_exit)
    monkeypatch.setattr(runtime_cli.multiprocessing, "active_children", lambda: workers)

    read_fd, write_fd = os.pipe()
    try:
        runtime_cli._exit_when_parent_closes(read_fd)

        # The watched fd is now devnull rather than the pipe, so workers that
        # reopen stdin don't queue up behind the watcher's read. Checked without
        # reading, which would block on the pipe if this regressed.
        assert stat.S_ISCHR(os.fstat(read_fd).st_mode)
        assert os.read(read_fd, 1) == b""

        # A stray byte is not the parent going away.
        os.write(write_fd, b"x")
        assert not exited.wait(0.2)
    finally:
        # Found while the pipe is still open, so the watcher can't have finished.
        watchers = [t for t in threading.enumerate() if t.name == "parent-watch"]
        os.close(write_fd)
        os.close(read_fd)
        # Wait for the watcher before the fakes are undone, however the test
        # went, so it can't reach the real os._exit and take pytest with it.
        for watcher in watchers:
            watcher.join(timeout=10)

    assert len(watchers) == 1
    assert not watchers[0].is_alive()
    assert exit_codes == [1]
    assert killed == workers
