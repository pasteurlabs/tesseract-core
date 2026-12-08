# Copyright 2025 Pasteur Labs. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""`tesseract build-venv` and `tesseract from-source`, run as real subprocesses.

Docker is made unusable for all of them, since the point of these commands is
that they never need it.
"""

import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest
import requests

from tesseract_core.sdk import venv_provision

EXAMPLES = Path(__file__).parents[2] / "examples"

# A Docker that fails whenever it is called, so any accidental use shows.
NO_DOCKER = shlex.join([sys.executable, "-c", "import sys; sys.exit(1)"])


@pytest.fixture(scope="module")
def helloworld(tmp_path_factory) -> Path:
    """A copy of examples/helloworld with its environment built, shared by the module.

    Copied so that the environment does not land in the repo, and built through
    `tesseract build-venv`, which is one of the things under test.
    """
    src = tmp_path_factory.mktemp("from-source") / "helloworld"
    shutil.copytree(
        EXAMPLES / "helloworld",
        src,
        ignore=shutil.ignore_patterns(".venv", ".tesseract-venv", "__pycache__"),
    )
    result = tesseract("build-venv", src)
    assert result.returncode == 0, result.stderr
    return src


def tesseract(*args, **kwargs) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["tesseract", *map(str, args)],
        capture_output=True,
        check=False,
        text=True,
        env={**os.environ, "TESSERACT_DOCKER_EXECUTABLE": NO_DOCKER},
        **kwargs,
    )


def test_build_venv_prints_the_interpreter_from_source_uses(helloworld):
    result = tesseract("build-venv", helloworld)

    assert result.returncode == 0, result.stderr
    printed = Path(result.stdout.strip())
    assert printed == venv_provision.resolve_python_executable(
        helloworld / "tesseract_api.py", sync=False
    )
    assert printed.is_file()
    # Up to date, so this second call must not have rebuilt anything.
    assert "Building an environment" not in result.stderr


def test_from_source_is_shorthand_for_the_runtime(helloworld, tmp_path):
    payload = json.dumps({"inputs": {"name": "Osborne"}})

    result = tesseract("from-source", helloworld, "apply", payload)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == {"greeting": "Hello Osborne!"}

    # The runtime's global options may go before the command, after it or after
    # the payload, flags included; PATH may also name the file.
    result = tesseract(
        "from-source",
        helloworld / "tesseract_api.py",
        "--output-path",
        tmp_path,
        "apply",
        "--output-file",
        "result.json",
        "--profiling",
        payload,
        "--gpu-transport",
        "none",
    )
    assert result.returncode == 0, result.stderr
    assert json.loads((tmp_path / "result.json").read_text()) == {
        "greeting": "Hello Osborne!"
    }


def test_from_source_exits_with_the_runtimes_exit_code(helloworld):
    """A failing command fails the same way it would under tesseract-runtime."""
    bad_payload = json.dumps({"inputs": {}})

    result = tesseract("from-source", helloworld, "apply", bad_payload)

    runtime = subprocess.run(
        [
            venv_provision.resolve_python_executable(
                helloworld / "tesseract_api.py", sync=False
            ).parent
            / ("tesseract-runtime.exe" if os.name == "nt" else "tesseract-runtime"),
            "apply",
            bad_payload,
        ],
        capture_output=True,
        check=False,
        text=True,
        env={**os.environ, "TESSERACT_API_PATH": str(helloworld / "tesseract_api.py")},
    )
    assert runtime.returncode != 0
    assert result.returncode == runtime.returncode


def test_help_after_path_comes_from_the_tesseract(helloworld):
    # The runtime keeps stdout for results, so its help arrives on stderr.
    # Its commands, as this Tesseract has them:
    result = tesseract("from-source", helloworld, "--help")
    assert result.returncode == 0, result.stderr
    assert "apply" in result.stderr

    # A command's help, schema included:
    result = tesseract("from-source", helloworld, "apply", "--help")
    assert result.returncode == 0, result.stderr
    assert "Greet a person" in result.stderr

    # A global option after the command doesn't stop that.
    result = tesseract(
        "from-source", helloworld, "apply", "--output-format", "json", "--help"
    )
    assert result.returncode == 0, result.stderr
    assert "Greet a person" in result.stderr

    # Before PATH there is no Tesseract to ask, so the help is our own.
    result = tesseract("from-source", "--help")
    assert result.returncode == 0, result.stderr
    assert "tesseract-runtime" in result.stdout

    result = tesseract("from-source")
    assert result.returncode != 0
    assert "Missing argument 'PATH'" in result.stderr


def test_commands_the_sdk_does_not_know_are_left_to_the_runtime(helloworld):
    """Nothing about the runtime's commands is hard-coded in the SDK."""
    result = tesseract("from-source", helloworld, "no-such-command")

    assert result.returncode != 0
    assert "No such command 'no-such-command'" in result.stderr


def test_no_sync_uses_a_stale_environment_and_check_reports_it(helloworld):
    requirements = helloworld / "tesseract_requirements.txt"
    original = requirements.read_text()
    requirements.write_text(original + "\n# changed, so the stamp is stale\n")
    try:
        result = tesseract("build-venv", "--check", helloworld)
        assert result.returncode != 0
        assert "out of date" in result.stderr

        result = tesseract(
            "from-source",
            "--no-sync",
            helloworld,
            "apply",
            json.dumps({"inputs": {"name": "Stale"}}),
        )
        assert result.returncode == 0, result.stderr
        assert json.loads(result.stdout) == {"greeting": "Hello Stale!"}
        assert "out of date" in result.stderr
        assert "Building an environment" not in result.stderr
    finally:
        requirements.write_text(original)

    result = tesseract("build-venv", "--check", helloworld)
    assert result.returncode == 0, result.stderr


def test_no_sync_without_an_environment_says_how_to_build_one(tmp_path):
    src = tmp_path / "helloworld"
    shutil.copytree(
        EXAMPLES / "helloworld",
        src,
        ignore=shutil.ignore_patterns(".venv", ".tesseract-venv", "__pycache__"),
    )

    result = tesseract("from-source", "--no-sync", src, "apply", "{}")

    assert result.returncode != 0
    assert "tesseract build-venv" in result.stderr
    assert not (src / ".tesseract-venv").exists()


def test_serve_runs_in_the_foreground_until_interrupted(helloworld, free_port):
    popen_kwargs = (
        {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
        if os.name == "nt"
        else {}
    )
    proc = subprocess.Popen(
        [
            "tesseract",
            "from-source",
            str(helloworld),
            "serve",
            "--port",
            str(free_port),
        ],
        env={**os.environ, "TESSERACT_DOCKER_EXECUTABLE": NO_DOCKER},
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        **popen_kwargs,
    )
    try:
        deadline = time.monotonic() + 60
        while True:
            assert proc.poll() is None, "server exited early"
            assert time.monotonic() < deadline, "server did not start in time"
            try:
                response = requests.get(
                    f"http://127.0.0.1:{free_port}/health", timeout=1
                )
            except requests.exceptions.ConnectionError:
                time.sleep(0.2)
                continue
            assert response.status_code == 200
            break

        response = requests.post(
            f"http://127.0.0.1:{free_port}/apply",
            json={"inputs": {"name": "Osborne"}},
            timeout=10,
        )
        assert response.json() == {"greeting": "Hello Osborne!"}

        # What Ctrl+C sends; Windows can only signal a whole process group.
        proc.send_signal(signal.CTRL_BREAK_EVENT if os.name == "nt" else signal.SIGINT)
        proc.wait(timeout=30)
        if os.name != "nt":
            assert proc.returncode == 0
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()


def test_global_option_missing_its_value_fails_loudly(helloworld):
    result = tesseract("from-source", helloworld, "serve", "--host", "--debug")
    assert result.returncode != 0
    assert "requires an argument" in result.stderr
