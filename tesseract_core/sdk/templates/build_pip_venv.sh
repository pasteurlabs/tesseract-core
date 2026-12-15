#!/bin/bash

# Copyright 2025 Pasteur Labs. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

set -e  # Exit immediately if a command exits with a non-zero status

# python_version and inherit_base_image_packages are mutually exclusive (enforced
# at config validation time), so at most one of these branches sets venv options.
if [ -n "${TESSERACT_PYTHON_VERSION:-}" ]; then
    uv python install "$TESSERACT_PYTHON_VERSION"
    uv venv --python "$TESSERACT_PYTHON_VERSION" /python-env
elif [ "${TESSERACT_INHERIT_BASE_IMAGE_PACKAGES:-0}" = "1" ]; then
    uv venv --system-site-packages /python-env
else
    uv venv /python-env
fi
source /python-env/bin/activate

# Set up host credentials (netrc + git-credentials) for authenticated indices,
# direct-reference wheels, and git+https dependencies. No-op if none declared.
source setup_host_credentials.sh

# Install dependencies from the requirements file. For a flat requirements.txt,
# local dependencies (if any) have been rewritten into it as paths under
# ./local_requirements/, so this single install covers both remote and local
# dependencies. A PEP 751 pylock.toml is installed as-is. `uv pip install -r`
# dispatches on the file format, so the same command handles both.
uv -v pip install --compile-bytecode -r "${TESSERACT_REQUIREMENTS_FILE:-tesseract_requirements.txt}"

# Install the runtime of the SDK building this image. If the requirements pulled in
# `tesseract-core` (which includes the runtime), replace it with the whole package
# of the SDK building this image instead, so the SDK matches the runtime.
if python -I -c "import importlib.metadata as m; m.version('tesseract-core')" > /dev/null 2>&1; then
    uv -v pip install --compile-bytecode --reinstall-package tesseract-core "./tesseract_core_package[runtime]"
else
    uv -v pip install --compile-bytecode ./tesseract_runtime
fi

# Install pip itself into the virtual environment for use by any custom build steps
uv pip install pip

if [ -n "${TESSERACT_PYTHON_VERSION:-}" ]; then
    # The venv's python binary is a symlink into the uv-managed installation
    # (e.g. /root/.local/share/uv/python/cpython-3.12-.../). Merge that
    # installation (stdlib, binary) into /python-env so the venv is fully
    # self-contained after Docker multi-stage COPY (which preserves symlinks).
    UV_PYTHON_DIR=$(dirname "$(dirname "$(readlink -f /python-env/bin/python)")")
    rm /python-env/bin/python /python-env/bin/python3 /python-env/bin/python3.*
    cp -a "$UV_PYTHON_DIR"/bin/* /python-env/bin/
    # The uv-managed installation is discarded after this stage, so prune it first:
    # - its site-packages bundles pip and setuptools, which would be copied over
    #   (and break) the venv's own;
    # - after the merge /python-env is its own base installation rather than a venv,
    #   so pip would honour the EXTERNALLY-MANAGED marker and refuse to install
    #   (e.g. `RUN pip install ...` in custom_build_steps).
    rm -rf "$UV_PYTHON_DIR"/lib/python3*/site-packages \
        "$UV_PYTHON_DIR"/lib/python3*/EXTERNALLY-MANAGED
    cp -a "$UV_PYTHON_DIR"/lib/* /python-env/lib/
    # A venv has no include/. Without it, cp would create include/ as a copy of
    # python3.X/, which puts Python.h one level above where sysconfig looks.
    mkdir -p /python-env/include
    cp -a "$UV_PYTHON_DIR"/include/* /python-env/include/

    # pyvenv.cfg still points `home` at the uv-managed installation, which does
    # not exist after the Docker multi-stage COPY. Point it at the now-local
    # binaries so the interpreter can locate its stdlib.
    sed -i "s|^home = .*|home = /python-env/bin|" /python-env/pyvenv.cfg
fi
