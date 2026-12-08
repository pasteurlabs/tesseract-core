# Copyright 2025 Pasteur Labs. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Build a Tesseract's Python environment on the host, for ``from_source``.

The host-side counterpart of the ``build_*_venv.sh`` templates run by
``tesseract build``. Public: :func:`acquire_environment`,
:func:`hold_environment` and the :class:`ManagedEnvironment` they return,
:func:`resolve_python_executable` and :func:`declared_env_and_metadata`.
"""

from __future__ import annotations

import contextlib
import functools
import hashlib
import json
import logging
import os
import re
import shutil
import subprocess
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from packaging.specifiers import InvalidSpecifier, SpecifierSet
from packaging.version import InvalidVersion, Version
from typing_extensions import Self

from .._deprecations import DEFAULT_BASE_IMAGE_CHANGE
from .api_parse import DEFAULT_PYTHON, ValidationError, get_config
from .config import get_config as get_sdk_config
from .engine import (
    _split_local_dependency,
    declared_requirements_file,
    get_runtime_dependencies,
    get_runtime_dir,
    parse_requirements,
)
from .exceptions import UserError
from .file_lock import LockedFile, lock_file

logger = logging.getLogger("tesseract")


# Would point another interpreter at this process's packages.
SCRUBBED_IMPORT_VARS = ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV")

# Would redirect installs away from the environment we are building. Other
# PIP_* settings (index urls etc.) are honoured.
_SCRUBBED_INSTALL_VARS = ("PIP_TARGET", "PIP_PREFIX", "PIP_ROOT", "PIP_USER")


# Deliberately not `.venv`: that one is the user's, and we neither read nor write it.
_MANAGED_VENV_NAME = ".tesseract-venv"

# Digest of what the environment was built from; see acquire_environment.
_STAMP_NAME = ".tesseract-stamp.json"


def _python_in(prefix: Path) -> Path:
    """Path to the interpreter inside an environment directory."""
    if os.name == "nt":
        return prefix / "Scripts" / "python.exe"
    return prefix / "bin" / "python"


def _declared_requirements(api_path: Path) -> tuple[Any, Path | None]:
    """Return the build config and requirements file (None if there is none)."""
    src_dir = api_path.parent

    if not (src_dir / "tesseract_config.yaml").is_file():
        raise UserError(
            f"No tesseract_config.yaml next to {api_path.name}, so there is no "
            "way to tell what this Tesseract needs installed. Add one, or pass "
            "`python_executable` to name an interpreter that already has what "
            "it needs."
        )

    try:
        build_config = get_config(src_dir).build_config
    except ValidationError as e:
        raise UserError(
            f"Could not read {src_dir / 'tesseract_config.yaml'}, so there is no "
            f"way to tell what this Tesseract needs installed: {e}"
        ) from e

    return build_config, declared_requirements_file(src_dir, build_config)


def _uv() -> tuple[str, ...]:
    """How to invoke uv, or raise explaining what to do without it."""
    uv = get_sdk_config().uv_executable
    if shutil.which(uv[0]) is None:
        raise RuntimeError(
            "uv is needed to build an environment for this Tesseract and was "
            "not found on PATH. Install it "
            "(https://docs.astral.sh/uv/getting-started/installation/), point "
            "TESSERACT_UV_EXECUTABLE at it, or pass `python_executable` to name "
            "an interpreter that already has the Tesseract's dependencies and "
            "`tesseract-core[runtime]`."
        )
    return uv


def _conda() -> tuple[str, ...]:
    """How to invoke conda, or raise explaining what to do without it."""
    conda = get_sdk_config().conda_executable
    if shutil.which(conda[0]) is None:
        raise RuntimeError(
            "This Tesseract declares `requirements.provider: conda`, but conda "
            f"(`{conda[0]}`) was not found. Install it "
            "(https://docs.conda.io/projects/conda/en/latest/user-guide/install/), "
            "point TESSERACT_CONDA_EXECUTABLE at it or at a conda-compatible tool "
            "such as mamba, or pass `python_executable` to name an interpreter "
            "that already has the Tesseract's dependencies and "
            "`tesseract-core[runtime]`."
        )
    return conda


@functools.cache
def _runtime_source_hash() -> str:
    """Digest of the runtime source.

    Not `__version__`, which does not change when the runtime is edited in a
    development checkout.
    """
    digest = hashlib.sha256()
    for path in sorted(get_runtime_dir().rglob("*.py")):
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _expected_stamp(build_config: Any, requirements_file: Path | None) -> str:
    """Digest of everything an environment is built from."""
    digest = hashlib.sha256()
    digest.update(_runtime_source_hash().encode())
    digest.update(json.dumps(get_runtime_dependencies()).encode())
    provider = build_config.requirements.provider
    settings = {
        "provider": provider,
        "python_version": _build_python_version(build_config)
        if provider == "uv-pip"
        else None,
        "inherit_base_image_packages": build_config.inherit_base_image_packages,
        "build_env": build_config.build_env,
    }
    digest.update(json.dumps(settings, sort_keys=True).encode())
    if requirements_file is not None:
        digest.update(requirements_file.read_bytes())
    return digest.hexdigest()


def _read_stamp(dest: Path) -> str | None:
    """The digest the environment at `dest` was stamped with, if any."""
    try:
        stamped = json.loads((dest / _STAMP_NAME).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return stamped.get("digest")


def _stamp_matches(dest: Path, stamp: str) -> bool:
    """Whether there is an environment at `dest` stamped with `stamp`."""
    return _python_in(dest).is_file() and _read_stamp(dest) == stamp


def _write_stamp(dest: Path, stamp: str) -> None:
    """Record what the environment was built from."""
    (dest / _STAMP_NAME).write_text(json.dumps({"digest": stamp}), encoding="utf-8")


def _run(
    command: Sequence[Any],
    what: str,
    *,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
) -> None:
    """Run a command with extra `env` on top of ours, raising if it fails."""
    argv = [str(part) for part in command]
    logger.debug("Running %s", " ".join(argv))
    # Importing a tesseract_api.py sets PYTHONPATH in this process.
    dropped = SCRUBBED_IMPORT_VARS + _SCRUBBED_INSTALL_VARS
    full_env = {k: v for k, v in os.environ.items() if k not in dropped}
    full_env.update(env or {})
    result = subprocess.run(
        argv,
        capture_output=True,
        text=True,
        env=full_env,
        cwd=None if cwd is None else str(cwd),
        check=False,
    )
    if result.returncode != 0:
        output = (result.stderr or result.stdout or "").strip()
        raise RuntimeError(f"{what} failed:\n{output[-2000:]}")


def _local_directories(requirements_file: Path) -> list[str]:
    """Local directory requirements, as editable install specs.

    Installed editable so that edits show up without a rebuild; a container
    build installs a copy instead.
    """
    local, _ = parse_requirements(requirements_file)
    specs = []
    for line in local:
        path, extras = _split_local_dependency(line)
        resolved = (requirements_file.parent / path).resolve()
        if resolved.is_dir():
            specs.append(f"{resolved}{extras}")
    return specs


def _interpreter_version(python_executable: Path) -> Version:
    """The full version of a Python interpreter, e.g. 3.11.13."""
    # -I and -S keep environment variables, the user site and .pth files from
    # running anything that could print to stdout; platform needs neither.
    result = subprocess.run(
        [
            str(python_executable),
            "-I",
            "-S",
            "-c",
            "import platform; print(platform.python_version())",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    try:
        return Version(result.stdout.strip())
    except InvalidVersion:
        output = (result.stderr or result.stdout).strip()
        raise RuntimeError(
            f"Could not determine the version of {python_executable}:\n{output}"
        ) from None


def _check_lockfile_python(lockfile: Path, python_executable: Path) -> None:
    """Raise if a PEP 751 lockfile's ``requires-python`` excludes the interpreter.

    The uv pinned for container builds refuses such a lockfile itself, but older
    uv installs it anyway, so check here rather than rely on the uv on PATH.
    """
    try:
        import tomllib
    except ModuleNotFoundError:  # Python 3.10; pip is an SDK dependency.
        from pip._vendor import tomli as tomllib

    try:
        with lockfile.open("rb") as handle:
            declared = tomllib.load(handle).get("requires-python")
    except (OSError, ValueError) as e:
        raise UserError(f"Could not read {lockfile}: {e}") from e
    if declared is None:
        return
    try:
        allowed = SpecifierSet(declared)
    except (InvalidSpecifier, TypeError) as e:
        raise UserError(
            f"{lockfile.name} has an invalid requires-python: {declared!r}"
        ) from e

    version = _interpreter_version(python_executable)
    if not allowed.contains(version, prereleases=True):
        # Worded like uv's own error, which a container build reports.
        raise UserError(
            f"The requested interpreter resolved to Python {version}, which is "
            f"incompatible with {lockfile.name}'s Python requirement: `{declared}`. "
            "Set `build_config.requirements.python_version` in tesseract_config.yaml "
            "to a version it allows."
        )


def _build_python_version(build_config: Any) -> str | None:
    """The Python to build a uv-pip environment on, as a `uv venv --python` request.

    Whatever a container build would use: the declared ``python_version``, else
    the default base image's Python. None (for ``inherit_base_image_packages``)
    leaves the choice to uv.
    """
    declared = build_config.effective_python_version
    if declared is not None:
        return declared
    if build_config.inherit_base_image_packages:
        return None
    return DEFAULT_PYTHON


def _warn_about_default_python() -> None:
    """Warn that the default base image's Python, used here, is about to change.

    The from_source counterpart of engine._warn_about_default_base_image; see
    DEFAULT_BASE_IMAGE_CHANGE in tesseract_core/_deprecations.py. Here only
    python_version matters (base_image does not pick this Python), so that is
    what the warning points to.
    """
    logger.warning(
        f"build_config.requirements.python_version is not set, so this environment "
        f"is built on Python {DEFAULT_PYTHON}, the Python of the default "
        f"base image. That will change to Python 3.13 in the first minor release "
        f"after {DEFAULT_BASE_IMAGE_CHANGE:%Y-%m-%d}. To pin, set it with "
        f"the `python_version` field in tesseract_config.yaml."
    )


def _ensure_runtime(
    python_executable: Path,
    installer: Sequence[Any] | None = None,
    env: dict[str, str] | None = None,
) -> None:
    """Install the runtime, staged from this SDK's source as in a container build."""
    from .engine import stage_runtime_package

    what = "Installing the Tesseract runtime"
    with tempfile.TemporaryDirectory() as scratch:
        staged = stage_runtime_package(Path(scratch) / "tesseract_runtime")
        if installer is not None:
            # pip compiles bytecode by default; uv has to be asked.
            _run([*installer, "install", staged], what, env=env)
        else:
            _run(
                [
                    *_uv(),
                    "pip",
                    "install",
                    "--compile-bytecode",
                    "--python",
                    python_executable,
                    staged,
                ],
                what,
                env=env,
            )


def _create_venv(
    dest: Path,
    python_version: str | None = None,
    *,
    system_site_packages: bool = False,
    env: dict[str, str] | None = None,
) -> Path:
    """Create a uv virtual environment at `dest` and return its interpreter."""
    command = [*_uv(), "venv", str(dest)]
    # Config validation makes these mutually exclusive, as in a build.
    if python_version:
        command += ["--python", python_version]
    elif system_site_packages:
        command += ["--system-site-packages"]
    _run(command, f"Creating a virtual environment at {dest}", env=env)
    return _python_in(dest)


def _build_pip_venv(
    dest: Path, build_config: Any, requirements_file: Path | None
) -> Path:
    """Build a uv environment, following ``build_pip_venv.sh``."""
    env = build_config.build_env
    python_version = _build_python_version(build_config)
    if (
        build_config.effective_python_version is None
        and python_version == DEFAULT_PYTHON
    ):
        _warn_about_default_python()
    python_executable = _create_venv(
        dest,
        python_version,
        system_site_packages=build_config.inherit_base_image_packages,
        env=env,
    )
    if requirements_file is not None and build_config.requirements.is_pylock:
        _check_lockfile_python(requirements_file, python_executable)
    if requirements_file is not None:
        try:
            # `-r` handles flat files and PEP 751 lockfiles alike, as in
            # build_pip_venv.sh. Run from the file's directory so relative local
            # paths in it resolve.
            _run(
                [
                    *_uv(),
                    "pip",
                    "install",
                    "--compile-bytecode",
                    "--python",
                    python_executable,
                    "-r",
                    requirements_file.name,
                ],
                f"Installing {requirements_file.name}",
                cwd=requirements_file.parent,
                env=env,
            )
        except RuntimeError as e:
            if build_config.effective_python_version is not None:
                raise
            raise RuntimeError(
                f"{e}\n\nThis environment was built on Python {python_version}, "
                "the default (as in `tesseract build`). If the error above says a "
                "dependency needs another Python, set "
                "`build_config.requirements.python_version` in tesseract_config.yaml."
            ) from e
        if not build_config.requirements.is_pylock:
            editable = _local_directories(requirements_file)
            if editable:
                _run(
                    [
                        *_uv(),
                        "pip",
                        "install",
                        "--python",
                        python_executable,
                        *(arg for spec in editable for arg in ("-e", spec)),
                    ],
                    "Installing local requirements as editable",
                    env=env,
                )
    _ensure_runtime(python_executable, env=env)
    return python_executable


def _build_conda_env(
    dest: Path, requirements_file: Path, env: dict[str, str] | None = None
) -> Path:
    """Build a conda environment, following ``build_conda_venv.sh``."""
    python_executable = _python_in(dest)
    _run(
        [
            *_conda(),
            "env",
            "create",
            "--file",
            requirements_file,
            "-p",
            dest,
            "--quiet",
        ],
        f"Running `conda env create` for {dest}",
        env=env,
    )

    if not python_executable.is_file():
        # conda happily creates an environment with no python in it.
        raise UserError(
            f"{requirements_file.name} produced an environment with no Python "
            f"in {dest}. Declare a python version in it, for example "
            "`dependencies: [python=3.12]`."
        )

    # Not uv, which cannot see all conda-installed packages and would
    # reinstall them from PyPI.
    _ensure_runtime(
        python_executable, installer=[python_executable, "-m", "pip"], env=env
    )
    return python_executable


def declared_env_and_metadata(
    api_path: Path,
) -> tuple[dict[str, str], dict[str, str]]:
    """The config's ``env`` and ``name``/``version``/``description``, as an image has them.

    Both are empty without a readable config, since an explicit
    ``python_executable`` does not require one.
    """
    try:
        config = get_config(api_path.parent)
    except (OSError, ValidationError):
        return {}, {}
    metadata = {
        "name": config.name,
        "version": config.version,
        "description": config.description,
    }
    return dict(config.env), metadata


@contextlib.contextmanager
def _build_lock(root: Path):
    """Hold an exclusive, cross-process lock for building in `root`.

    The lock file lives in the temp dir, keyed on `root`, so nothing is left
    in the Tesseract's directory.
    """
    key = hashlib.sha256(str(root.resolve()).encode()).hexdigest()[:16]
    lock_path = Path(tempfile.gettempdir()) / f"tesseract-venv-{key}.lock"
    with lock_file(lock_path, shared=False):
        yield


class ManagedEnvironment:
    """A managed environment, held in use so that it is not deleted.

    Returned by :func:`acquire_environment` and :func:`hold_environment`. It
    holds a shared lock that keeps the environment from being pruned, so hold
    it for as long as anything runs from the environment and :meth:`release`
    it after. It is also released when garbage collected, and by the OS when
    the process exits.
    """

    def __init__(self, python_executable: Path, lock: LockedFile | None) -> None:
        self.python_executable = python_executable
        self._lock = lock

    @property
    def lock_fd(self) -> int | None:
        """The descriptor the lock is held through; None once released, or if nothing is held.

        On POSIX, ``os.set_inheritable(lock_fd, True)`` before ``os.execve``
        keeps the environment held by the program exec'd into, for as long as
        it runs: a ``flock`` lock belongs to the open file, not the process.
        """
        return None if self._lock is None else self._lock.fd

    def release(self) -> None:
        """Let the environment be pruned again. Safe to call more than once."""
        if self._lock is not None:
            self._lock.release()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.release()


# Inside _MANAGED_VENV_NAME:
#
#   <stamp[:16]>/       One environment per stamp, so that a stale environment
#                       is a different directory rather than one rebuilt in
#                       place. Complete once _STAMP_NAME is written, last.
#   <stamp[:16]>.lock   Held shared by every process that runs from the
#                       environment, and exclusive by whoever prunes it.
#   current             Names the environment built most recently.
_CURRENT_NAME = "current"
_ENV_DIR_NAME = re.compile(r"[0-9a-f]{16}")

# Present at the top of _MANAGED_VENV_NAME when the environment was built
# straight into it, as SDKs before the layout above did.
_LEGACY_MARKERS = ("pyvenv.cfg", "conda-meta", "bin", "Scripts", _STAMP_NAME)


def _environment_dir(root: Path, stamp: str) -> Path:
    """Where the environment stamped `stamp` lives."""
    return root / stamp[:16]


def _in_use_lock_path(env_dir: Path) -> Path:
    """The lock file held by processes running from `env_dir`.

    Beside the environment rather than in it, so that deleting the environment
    never deletes the lock, and Windows can delete the directory while the lock
    file is open.
    """
    return env_dir.with_name(f"{env_dir.name}.lock")


def _hold_if_built(env_dir: Path, stamp: str) -> ManagedEnvironment | None:
    """Hold the environment at `env_dir` if it is complete and stamped `stamp`.

    Locks first and checks after: an environment is only pruned under an
    exclusive lock, so one that is still there once we hold a shared lock stays
    there until we let go. Checking first as well only saves creating a lock
    file for an environment that does not exist.
    """
    if not _stamp_matches(env_dir, stamp):
        return None
    try:
        lock = lock_file(_in_use_lock_path(env_dir), shared=True)
    except PermissionError:
        # We cannot create the lock file, so this is someone else's directory.
        # Use the environment unheld, as before locks existed.
        logger.debug("Cannot lock %s; using it without holding it", env_dir)
        lock = None
    if not _stamp_matches(env_dir, stamp):
        # Pruned while we waited for the lock.
        if lock is not None:
            lock.release()
        return None
    return ManagedEnvironment(_python_in(env_dir), lock)


def _remove_legacy_layout(root: Path) -> None:
    """Delete an environment built straight into `root` by an older SDK.

    Older SDKs took no locks, so there is no telling whether a Tesseract they
    served still runs from it. It is deleted anyway, as those SDKs did themselves
    whenever it went stale.
    """
    if any((root / marker).exists() for marker in _LEGACY_MARKERS):
        logger.info(
            "Removing the environment in %s, built by an older version of Tesseract",
            root,
        )
        shutil.rmtree(root)


def _write_current(root: Path, env_dir: Path) -> None:
    """Point `current` at `env_dir`, replacing it atomically."""
    temporary = root / f"{_CURRENT_NAME}.{os.getpid()}.tmp"
    temporary.write_text(env_dir.name, encoding="utf-8")
    os.replace(temporary, root / _CURRENT_NAME)


def _prune(root: Path, keep: Path) -> None:
    """Delete the environments in `root`, except `keep`, that nothing runs from.

    Anything running from an environment holds a shared lock on its lock file,
    so one we can lock exclusively without waiting is not in use. A lock file
    whose environment is already gone is removed the same way. Failures are
    left for the next build to retry: pruning must never fail a build.
    """
    names = {entry.name.removesuffix(".lock") for entry in root.iterdir()}
    for name in sorted(names):
        if name == keep.name or not _ENV_DIR_NAME.fullmatch(name):
            continue
        env_dir = root / name
        try:
            lock = lock_file(_in_use_lock_path(env_dir), shared=False, blocking=False)
        except OSError as e:
            logger.debug("Could not lock %s to prune it: %s", env_dir, e)
            continue
        if lock is None:
            logger.debug("Not pruning %s, which is in use", env_dir)
            continue
        try:
            if env_dir.exists():
                # Unstamp first, so that a deletion failing partway leaves an
                # incomplete environment, which nothing uses, rather than a
                # broken one that still looks complete.
                (env_dir / _STAMP_NAME).unlink(missing_ok=True)
                logger.debug("Pruning %s", env_dir)
                shutil.rmtree(env_dir)
        except OSError as e:
            logger.debug("Could not prune %s: %s", env_dir, e)
            lock.release()
        else:
            lock.release(unlink=True)


def acquire_environment(api_path: Path) -> ManagedEnvironment:
    """Build the Tesseract's managed environment if needed, and hold it in use.

    Environments live in ``.tesseract-venv`` next to ``tesseract_api.py``, one
    per stamp: a digest of the requirements, build settings and runtime source.
    Neither ``sys.executable`` nor a user's ``.venv`` is ever used; pass
    ``python_executable`` to ``serve`` to supply your own.

    When the stamp goes stale, a new environment is built from scratch beside
    the old one, which a running Tesseract may still be using. After a build,
    the environments nobody holds are deleted, so hold the returned one for as
    long as anything runs from it.

    The layout inside ``.tesseract-venv`` is internal; do not rely on it.
    """
    build_config, requirements_file = _declared_requirements(api_path)
    src_dir = api_path.parent
    root = src_dir / _MANAGED_VENV_NAME
    stamp = _expected_stamp(build_config, requirements_file)
    env_dir = _environment_dir(root, stamp)

    held = _hold_if_built(env_dir, stamp)
    if held is not None:
        logger.debug("Serving %s from %s", api_path.name, env_dir)
        return held

    if not os.access(src_dir, os.W_OK):
        raise UserError(
            f"Cannot build an environment for {api_path.name}: {src_dir} is not "
            "writable. Make it writable, or pass `python_executable` to name an "
            "interpreter that already has what the Tesseract needs."
        )

    with _build_lock(root):
        # Another process may have built it while we waited.
        held = _hold_if_built(env_dir, stamp)
        if held is not None:
            return held

        _remove_legacy_layout(root)
        _build(api_path, env_dir, stamp, build_config, requirements_file)
        _write_current(root, env_dir)
        # Held before pruning, and before letting go of the build lock, so that
        # no other process's pruning can take it either.
        held = _hold_if_built(env_dir, stamp)
        if held is None:
            raise RuntimeError(f"The environment just built at {env_dir} is gone")
        _prune(root, keep=env_dir)
    return held


def hold_environment(python_executable: str | Path) -> ManagedEnvironment:
    """Hold the managed environment an interpreter belongs to, if it belongs to one.

    For callers given an interpreter rather than a ``tesseract_api.py``, such
    as one from :func:`resolve_python_executable`. An interpreter outside any
    managed environment (one the user supplied) gets a holder that holds
    nothing.

    Raises:
        RuntimeError: if the interpreter's managed environment has been deleted.
    """
    python_executable = Path(os.path.abspath(python_executable))
    env_dir = python_executable.parent.parent
    is_managed = env_dir.parent.name == _MANAGED_VENV_NAME and bool(
        _ENV_DIR_NAME.fullmatch(env_dir.name)
    )
    if not is_managed:
        return ManagedEnvironment(python_executable, None)

    stamp = _read_stamp(env_dir)
    held = None if stamp is None else _hold_if_built(env_dir, stamp)
    if held is None:
        raise RuntimeError(
            f"The environment of {python_executable} has been deleted, because "
            "a newer one was built. Resolve the environment again."
        )
    held.python_executable = python_executable
    return held


def resolve_python_executable(api_path: Path) -> Path:
    """Return the interpreter of the Tesseract's managed environment, building it if needed.

    Like :func:`acquire_environment`, but without holding the environment:
    once a newer one has been built for this Tesseract, the environment
    returned may be deleted at any time, even while something runs from it.
    Prefer :func:`acquire_environment`, or :func:`hold_environment` on the
    result.
    """
    environment = acquire_environment(api_path)
    environment.release()
    return environment.python_executable


def _build(
    api_path: Path,
    dest: Path,
    stamp: str,
    build_config: Any,
    requirements_file: Path | None,
) -> None:
    """Build the managed environment at `dest` from scratch and stamp it."""
    logger.info("Building an environment for %s at %s", api_path.name, dest)
    if build_config.host_credentials:
        logger.warning(
            "build_config.host_credentials only applies to `tesseract build` and "
            "is ignored here; authenticated hosts must be reachable with your own "
            "credentials (e.g. ~/.netrc, a keyring, or UV_INDEX_* variables)."
        )
    # Anything already here is unstamped: a build that did not finish, or a
    # pruning that failed partway. Nothing runs from it, since using an
    # environment means finding its stamp. Installing over it would keep
    # whatever it got as far as installing.
    if dest.exists():
        shutil.rmtree(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)

    if build_config.requirements.provider == "conda":
        _build_conda_env(dest, requirements_file, build_config.build_env)
    else:
        _build_pip_venv(dest, build_config, requirements_file)

    _write_stamp(dest, stamp)
