#!/usr/bin/env python

# Copyright 2025 Pasteur Labs. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

import copy
import inspect
import json
import logging
import re
import shlex
import sys
import time
import webbrowser
from collections.abc import Iterable
from contextlib import nullcontext
from enum import Enum
from logging import getLogger
from pathlib import Path
from types import SimpleNamespace, UnionType
from typing import Annotated, Any, Literal, NoReturn, Union, get_args, get_origin

import typer
from jinja2 import Environment, PackageLoader, StrictUndefined
from pydantic import ValidationError as PydanticValidationError
from rich.console import Console as RichConsole
from rich.table import Table as RichTable

# typer vendors its own click (and does not depend on click), so context lookups
# must come from the click typer actually runs, not from a separately installed one.
from typer._click.globals import get_current_context

from . import engine, serving
from .api_parse import (
    EXPECTED_OBJECTS,
    ValidationError,
    get_config_keypaths,
    get_submodel_fields_in_tesseract_config,
)
from .config import get_config
from .docker_client import (
    APIError,
    BuildError,
    CLIDockerClient,
    Container,
    ContainerError,
    Image,
    ImageNotFound,
    NotFound,
)
from .exceptions import UserError
from .logs import DEFAULT_CONSOLE, set_logger

logger = getLogger("tesseract")

# Jinja2 Template Environment
ENV = Environment(
    loader=PackageLoader("tesseract_core.sdk", "templates"),
    undefined=StrictUndefined,
)

docker_client = CLIDockerClient()


app = typer.Typer(
    # Make -h an alias for --help
    context_settings={"help_option_names": ["-h", "--help"]},
    name="tesseract",
    pretty_exceptions_show_locals=False,
)

# Module-wide config
state = SimpleNamespace()
state.print_user_error_tracebacks = False

# Create a list of possible commands based on the ones in api_parse (kebab-cased)
POSSIBLE_CMDS = {
    re.sub(r"([a-z])([A-Z])", r"\1-\2", object.name).replace("_", "-").lower()
    for object in EXPECTED_OBJECTS
}
POSSIBLE_CMDS.update(
    {
        "health",
        "openapi-schema",
        "check",
        "check-gradients",
        "test",
        "serve",
    }
)

# Check that the only field that has nested models is build_config
assert len(get_submodel_fields_in_tesseract_config()) == 1
# Dot-separated keypaths a --config-override may target, recursing into nested
# sub-models (e.g. build_config.requirements.python_version).
POSSIBLE_KEYPATHS = get_config_keypaths()

# Traverse templates folder to seach for recipes
AVAILABLE_RECIPES = set()
for temp_with_path in ENV.list_templates(extensions=["py"]):
    temp_with_path = Path(temp_with_path)
    if temp_with_path.name == "tesseract_api.py" and temp_with_path.parent:
        AVAILABLE_RECIPES.add(str(temp_with_path.parent))
AVAILABLE_RECIPES = sorted(AVAILABLE_RECIPES)

LOGLEVELS = ("debug", "info", "warning", "error", "critical")
OUTPUT_FORMATS = ("json", "json+base64", "json+binref")
LIST_FORMATS = ("table", "json")
GPU_TRANSPORTS = ("none", *serving.GPU_TRANSPORTS)


def make_choice_enum(name: str, choices: Iterable[str]) -> type[Enum]:
    """Create a choice enum for Typer."""
    return Enum(name, [(choice.upper(), choice) for choice in choices], type=str)


def _enum_to_val(val: Any) -> Any:
    """Convert an Enum value to its raw representation."""
    if isinstance(val, Enum):
        return val.value
    return val


def _validate_tesseract_name(name: str | None) -> str:
    if name is None:
        if sys.stdout.isatty() and sys.stdin.isatty():
            name = typer.prompt("Enter a name for the Tesseract")
        else:
            raise typer.BadParameter(
                "Name must be provided as an argument or interactively."
            )

    forbidden_characters: str = ":;,.@#$%^&*()[]{}<>?|\\`~"
    if any(char in forbidden_characters for char in name) or any(
        char.isspace() for char in name
    ):
        raise typer.BadParameter(
            f"Name cannot contain whitespace or any of the following characters: {forbidden_characters}"
        )
    return name


def version_callback(value: bool | None) -> None:
    """Typer callback for version option."""
    if value:
        from tesseract_core import __version__

        typer.echo(__version__)
        raise typer.Exit()


LogLevelChoices = make_choice_enum("LogLevel", LOGLEVELS)
GPUTransportChoices = make_choice_enum("GpuTransport", GPU_TRANSPORTS)


@app.callback()
def main_callback(
    loglevel: Annotated[
        LogLevelChoices,
        typer.Option(
            help="Set the logging level. At debug level, also print tracebacks for user errors.",
            case_sensitive=False,
            show_default=True,
            metavar="LEVEL",
        ),
    ] = "info",
    version: Annotated[
        bool | None,
        typer.Option(
            "--version",
            callback=version_callback,
            is_eager=True,
            help="Print Tesseract CLI version and exit.",
        ),
    ] = None,
) -> None:
    """Tesseract: A toolkit for universal, autodiff-native software components."""
    loglevel: str = _enum_to_val(loglevel).lower()
    verbose_tracebacks = loglevel == "debug"
    state.print_user_error_tracebacks = verbose_tracebacks
    app.pretty_exceptions_show_locals = verbose_tracebacks

    set_logger(loglevel, catch_warnings=True, rich_format=True)

    try:
        get_config()
    except PydanticValidationError as err:
        message = [
            (
                "Error while parsing Tesseract configuration. "
                "Please check your environment variables."
            ),
            "Errors found:",
        ]
        for error in err.errors():
            message.append(
                f' - TESSERACT_{str(error["loc"][0]).upper()}="{error["input"]}": {error["msg"]}'
            )
        raise UserError("\n".join(message)) from None


def _parse_config_override(
    options: list[str] | None,
) -> dict[tuple[str, ...], str]:
    """Parse `["path1.path2.path3=value"]` into `{("path1", "path2", "path3"): "value"}`.

    Values are kept as raw strings and coerced to the target field's declared type
    when applied (see ``engine._coerce_config_override``), so that e.g.
    ``build_config.python_version=3.12`` does not need to be quoted.
    """
    if options is None:
        return {}

    def _parse_option(option: str) -> tuple[tuple[str, ...], str]:
        if "=" not in option:
            raise typer.BadParameter(
                f'Invalid config override "{option}" (must be `keypath=value`)',
                param_hint="config_override",
            )

        key, value = option.split("=", maxsplit=1)
        if not re.match(r"\w[\w|\.]*", key):
            raise typer.BadParameter(
                f'Invalid keypath "{key}" in config override "{option}"',
                param_hint="config_override",
            )

        path = tuple(key.split("."))
        return path, value

    return dict(_parse_option(option) for option in options)


@app.command("build")
@engine.needs_docker
def build_image(
    src_dir: Annotated[
        Path,
        typer.Argument(
            help=(
                "Source directory for the Tesseract. Must contain `tesseract_api.py` "
                "and `tesseract_config.yaml`."
            ),
            dir_okay=True,
            exists=True,
            file_okay=False,
            readable=True,
        ),
    ],
    tag: Annotated[
        str | None,
        typer.Option(
            "--tag",
            "-t",
            help="Tag for the resulting Tesseract. By default, this will "
            "be inferred from the version specified in tesseract_config.yaml, "
            "and the Tesseract will also be tagged as `latest`.",
        ),
    ] = None,
    build_dir: Annotated[
        Path | None,
        typer.Option(
            help="Directory to use for the build. Defaults to a temporary directory.",
            dir_okay=True,
            file_okay=False,
            writable=True,
        ),
    ] = None,
    forward_ssh_agent: Annotated[
        bool,
        typer.Option(
            help=(
                "Forward the SSH agent to the Docker build environment. "
                "Has to be provided if requirements.txt contains private dependencies."
            ),
        ),
    ] = False,
    secret: Annotated[
        list[str] | None,
        typer.Option(
            "--secret",
            help=(
                "Supply a build secret via a BuildKit secret mount (never stored in "
                "the image). The only thing that currently consumes a secret is a "
                "``build_config.host_credentials`` entry: the ``id`` here must "
                "match the ``secret_id`` declared on such an entry. "
                "Format: ``id=<id>,env=<VAR>`` to read from an environment "
                "variable, or ``id=<id>,src=<file>`` to read from a file. "
                "Repeatable."
            ),
            metavar="id=NAME,env=VAR|src=FILE",
        ),
    ] = None,
    config_override: Annotated[
        list[str] | None,
        typer.Option(
            help=(
                "Override a configuration option in the Tesseract. "
                "Format: ``keypath=value`` where ``keypath`` is a dot-separated path to the "
                "attribute in tesseract_config.yaml. "
                "Possible keypaths are: "
                f"{', '.join(POSSIBLE_KEYPATHS)}. \n"
                "\nExample: ``--config-override build_config.target_platform=linux/arm64``."
            ),
            metavar="KEYPATH=VALUE",
        ),
    ] = None,
    generate_only: Annotated[
        bool,
        typer.Option(
            help="Only generate the build context and do not actually build the image."
        ),
    ] = False,
) -> None:
    """Build a container image from a Tesseract source directory.

    The passed directory must contain the files `tesseract_api.py` and `tesseract_config.yaml`
    (can be created via `tesseract init`).

    Prints the built images as JSON array to stdout, for example: `["mytesseract:latest"]`.
    If `--generate-only` is set, the path to the build context is printed instead.
    """
    if config_override is None:
        config_override = []

    parsed_config_override = _parse_config_override(config_override)

    if generate_only:
        progress_indicator = nullcontext()
    else:
        progress_indicator = DEFAULT_CONSOLE.status(
            "[white]Processing", spinner="dots", spinner_style="white"
        )

    try:
        with progress_indicator:
            build_out = engine.build_tesseract(
                src_dir,
                tag,
                build_dir=build_dir,
                inject_ssh=forward_ssh_agent,
                secrets=secret,
                config_override=parsed_config_override,
                generate_only=generate_only,
                stream_logs=logger.debug,
            )
    except BuildError as e:
        loglevel = logging.getLogger("tesseract").handlers[0].level
        error_string = "Error building Tesseract."
        if loglevel <= logging.DEBUG:
            # Build logs already streamed via logger.debug
            pass
        elif loglevel <= logging.ERROR:
            # Re-emit build log at error level so it's visible
            logger.error("\n".join(e.build_log))
        else:
            error_string = (
                "Error building Tesseract. "
                "Run with `--loglevel debug` for more details."
            )
        raise UserError(error_string) from None
    except APIError as e:
        raise UserError(f"Docker server error: {e}") from e
    except TypeError as e:
        raise UserError(f"Input error building Tesseract: {e}") from e
    except PermissionError as e:
        raise UserError(f"Permission denied: {e}") from e
    except ValidationError as e:
        raise UserError(f"Error validating tesseract_api.py: {e}") from e

    if generate_only:
        # output is the path to the build context
        build_dir = build_out
        typer.echo(build_dir)
    else:
        # output is the built image
        image = build_out
        logger.info(f"Built image {image.short_id}, {image.tags}")
        typer.echo(json.dumps(image.tags))


RecipeChoices = make_choice_enum("Recipe", AVAILABLE_RECIPES)


@app.command("init")
def init(
    name: Annotated[
        # Guaranteed to be a string by _validate_tesseract_name
        str,
        typer.Option(
            help="Tesseract name as specified in tesseract_config.yaml. Will be empty if not provided.",
            callback=_validate_tesseract_name,
            show_default=False,
        ),
    ] = "",
    target_dir: Annotated[
        Path,
        typer.Option(
            help="Path to the directory where the Tesseract API module should be created.",
            dir_okay=True,
            file_okay=False,
            writable=True,
            show_default="current directory",
        ),
    ] = Path("."),
    recipe: Annotated[
        RecipeChoices,
        typer.Option(
            help="Use a pre-configured template to initialize Tesseract API and configuration.",
        ),
    ] = "base",
) -> None:
    """Initialize a new Tesseract API module."""
    recipe: str = _enum_to_val(recipe)
    logger.info(f"Initializing Tesseract {name} in directory: {target_dir}")
    try:
        engine.init_api(target_dir, name, recipe=recipe)
    except FileExistsError as e:
        raise UserError(f"Cannot initialize Tesseract: {e}") from e


def _validate_port(port: str | None) -> str | None:
    """Validate port input."""
    if port is None:
        return None

    port = port.strip()
    try:
        if "-" in port:
            start, end = port.split("-")
        else:
            start = end = port
        start, end = int(start), int(end)
    except ValueError as ex:
        raise typer.BadParameter(
            (f"Port '{port}' must be single integer or a range (e.g. -p '8000-8080')."),
            param_hint="port",
        ) from ex

    if start > end:
        raise typer.BadParameter(
            (
                f"Start port '{start}' must be less than "
                f"or equal to end port '{end}' (e.g. -p '8000-8080')."
            ),
            param_hint="port",
        )

    if not (0 <= start <= 65535) or not (0 <= end <= 65535):
        raise typer.BadParameter(
            f"Ports '{port}' must be between 0 and 65535.",
            param_hint="port",
        )
    return port


def _parse_environment(
    environment: list[str] | None,
) -> dict[str, str] | None:
    """Parse environment variables from a list to a dictionary."""
    if environment is None:
        return None

    env_dict = {}
    for env in environment:
        if "=" not in env:
            raise typer.BadParameter(
                f"Environment variable '{env}' must be in the format 'key=value'.",
                param_hint="environment",
            )
        key, value = env.split("=", maxsplit=1)
        env_dict[key] = value
    return env_dict


OutputFormatChoices = make_choice_enum("OutputFormat", OUTPUT_FORMATS)


@app.command("serve")
@engine.needs_docker
def serve(
    image_name: Annotated[
        str,
        typer.Argument(..., help="Tesseract image name"),
    ],
    volume: Annotated[
        list[str] | None,
        typer.Option(
            "-v",
            "--volume",
            help="Bind mount a volume in all Tesseracts, in Docker format: source:target[:ro|rw]",
            metavar="source:target",
            show_default=False,
        ),
    ] = None,
    environment: Annotated[
        list[str] | None,
        typer.Option(
            "--env",
            "-e",
            help="Set environment variables in the Tesseract containers, in Docker format: key=value.",
        ),
    ] = None,
    port: Annotated[
        str | None,
        typer.Option(
            "--port",
            "-p",
            help="Optional port/port range to serve the Tesseract on (e.g. -p '8080-8082'). "
            "Port must be between 1025 and 65535.",
            callback=_validate_port,
        ),
    ] = None,
    network: Annotated[
        str | None,
        typer.Option(
            "--network",
            help="Network to use for the Tesseract container, analogous to Docker's --network option. "
            "For example, 'host' uses the host system's network. Alternatively, you can create a custom "
            "network with `docker network create <network-name>` and use it here.",
            show_default=False,
        ),
    ] = None,
    network_alias: Annotated[
        str | None,
        typer.Option(
            "--network-alias",
            help="Network alias to use for the Tesseract container. This makes the Tesseract accessible "
            "via this alias within the specified network. Must be used with --network.",
            show_default=False,
        ),
    ] = None,
    host_ip: Annotated[
        str,
        typer.Option(
            "--host-ip",
            help=(
                "IP address of the host to bind the Tesseract to. "
                "Defaults to 127.0.0.1 (localhost). To bind to all interfaces, use '0.0.0.0'. "
                "WARNING: This may expose Tesseract to all local networks, use with caution."
            ),
        ),
    ] = "127.0.0.1",
    gpus: Annotated[
        list[str] | None,
        typer.Option(
            "--gpus",
            metavar="'all' | int",
            help=(
                "IDs of host Nvidia GPUs to make available in the Tesseract. "
                "You can use all GPUs via `--gpus all` or pass (multiple) IDs: `--gpus 0 --gpus 1`."
            ),
        ),
    ] = None,
    gpu_transport: Annotated[
        list[GPUTransportChoices] | None,
        typer.Option(
            "--gpu-transport",
            help=(
                "GPU transport the served Tesseract accepts. Repeat to enable "
                "several, e.g. `--gpu-transport cuda_ipc --gpu-transport nixl`. "
                "Default `none` copies arrays from GPU to the host and cannot "
                "be combined with other transports. "
                "`cuda_ipc` passes them by reference and requires a shared IPC "
                "namespace. `nixl` passes them by reference, also across hosts, "
                "and runs the container on the host network. Any transport "
                "requires `--gpus` and `--num-workers 1`."
            ),
            show_default=False,
        ),
    ] = None,
    num_workers: Annotated[
        int,
        typer.Option(
            "--num-workers",
            help="Number of worker processes to use when serving the Tesseract.",
            show_default=True,
        ),
    ] = 1,
    debug: Annotated[
        bool,
        typer.Option(
            "--debug",
            help=(
                "Enable debug mode. This will propagate full tracebacks to the client "
                "and start a debugpy server in the Tesseract. "
                "WARNING: This may expose sensitive information, use with caution (and never in production)."
            ),
        ),
    ] = False,
    skip_health_check: Annotated[
        bool,
        typer.Option(
            "--skip-health-check",
            help=(
                "Skip the startup health check. Useful for Tesseracts with slow "
                "initialization (e.g., Julia runtime startup, large model loading). "
                "The caller is responsible for ensuring readiness, e.g. by polling /health."
            ),
        ),
    ] = False,
    startup_timeout: Annotated[
        float,
        typer.Option(
            "--startup-timeout",
            help=(
                "How long to wait, in seconds, for the Tesseract to answer a health "
                "check. Raise it for one that is slow to initialize, in preference "
                "to skipping the check altogether."
            ),
        ),
    ] = serving.DEFAULT_STARTUP_TIMEOUT,
    user: Annotated[
        str | None,
        typer.Option(
            "--user",
            help=(
                "User to run the Tesseracts as e.g. '1000' or '1000:1000' (uid:gid). "
                "Defaults to the current user."
            ),
        ),
    ] = None,
    memory: Annotated[
        str | None,
        typer.Option(
            "--memory",
            "-m",
            help=(
                "Memory limit for the container (e.g., '512m', '2g'). "
                "Minimum allowed value is 6m (6 megabytes)."
            ),
        ),
    ] = None,
    input_path: Annotated[
        str | None,
        typer.Option(
            "--input-path",
            "-i",
            help=(
                "Input path to read input files from, such as local directory or S3 URI "
                "(may be anything supported by fsspec)."
            ),
        ),
    ] = None,
    output_path: Annotated[
        str | None,
        typer.Option(
            "--output-path",
            "-o",
            help=(
                "Output path to write output files to, such as local directory or S3 URI "
                "(may be anything supported by fsspec)."
            ),
        ),
    ] = None,
    output_format: Annotated[
        OutputFormatChoices | None,
        typer.Option(
            "--output-format",
            "-f",
            help=("Output format to use for the Tesseract."),
        ),
    ] = None,
    docker_args: Annotated[
        str | None,
        typer.Option(
            "--runtime-args",
            help=(
                "Additional arguments to pass to the underlying container runtime (e.g., Docker). "
                "Example: --runtime-args '--shm-size=1g --cpus=2'"
            ),
            metavar="ARGS",
            show_default=False,
        ),
    ] = None,
) -> None:
    """Serve a Tesseract image in a container.

    On success, prints a JSON object with the container name, which
    `tesseract teardown` needs, and the port.

    To serve a Tesseract without building an image, use
    `tesseract from-source serve <path>` instead.
    """
    # Typer passes an empty list for an absent option; None defers to the
    # runtime config.
    gpu_transports: list[str] | None = [
        _enum_to_val(t) for t in gpu_transport or ()
    ] or None
    output_format: str | None = _enum_to_val(output_format)

    parsed_environment = _parse_environment(environment)

    if network_alias is not None and network is None:
        raise typer.BadParameter(
            "Network alias can only be used with a specified network.",
            param_hint="network_alias",
        )

    try:
        container_name, container = engine.serve(
            image_name,
            host_ip=host_ip,
            port=port,
            network=network,
            network_alias=network_alias,
            volumes=volume,
            environment=parsed_environment,
            gpus=gpus,
            gpu_transport=gpu_transports,
            debug=debug,
            num_workers=num_workers,
            user=user,
            memory=memory,
            input_path=input_path,
            output_path=output_path,
            output_format=_enum_to_val(output_format),
            docker_args=shlex.split(docker_args) if docker_args else None,
            skip_health_check=skip_health_check,
            startup_timeout=startup_timeout,
        )
    except RuntimeError as ex:
        raise UserError(
            f"Internal Docker error occurred while serving Tesseracts: {ex}"
        ) from ex
    except ValueError as ex:
        raise typer.BadParameter(
            f"Incorrect arguments provided to the serve command: {ex}"
        ) from ex

    container_ports = _display_container_meta(container)
    logger.info(
        f"Tesseract container name, use it with 'tesseract teardown' command: {container_name}"
    )
    container_meta = {"container_name": container_name, "containers": [container_ports]}
    json_info = json.dumps(container_meta)
    typer.echo(json_info, nl=False)


ListFormatChoices = make_choice_enum("ListFormat", LIST_FORMATS)


@app.command("list")
@engine.needs_docker
def list_tesseract_images(
    output_format: Annotated[
        ListFormatChoices,
        typer.Option(
            "--format",
            "-f",
            help="Output format to use. table uses rich formatting, json is machine-readable. ",
        ),
    ] = "table",
) -> None:
    """Display all Tesseract container images."""
    images = _get_tesseract_image_meta()
    if _enum_to_val(output_format) == "json":
        typer.echo(json.dumps(images))
    else:
        _display_tesseract_image_meta(images)


@app.command("ps")
@engine.needs_docker
def list_tesseract_containers() -> None:
    """Display all Tesseract containers."""
    _display_tesseract_containers_meta()


def _get_tesseract_image_meta() -> list[dict]:
    """Collect Tesseract image metadata, unabridged and free of display formatting."""
    images = []
    for image in docker_client.images.list():
        tesseract_vals = _get_tesseract_env_vals(image)
        if tesseract_vals:
            images.append(
                {
                    "id": image.id,
                    "name": tesseract_vals["TESSERACT_NAME"],
                    "tags": list(image.tags),
                    "version": tesseract_vals.get("TESSERACT_VERSION", ""),
                    "description": tesseract_vals.get("TESSERACT_DESCRIPTION", ""),
                }
            )
    return images


def _display_tesseract_image_meta(images: list[dict]) -> None:
    """Display Tesseract image metadata."""
    table = RichTable("ID", "Tags", "Name", "Version", "Description")
    for image in images:
        table.add_row(
            # Checksum Type + First 12 Chars of ID
            image["id"][:19],
            str(sorted(image["tags"])),
            image["name"],
            image["version"],
            image["description"].replace("\\n", " ").replace("\n", " "),
        )
    RichConsole().print(table)


def _display_tesseract_containers_meta() -> None:
    """Display Tesseract containers metadata."""
    table = RichTable(
        "ID", "Name", "Version", "Host Address", "Container Name", "Description"
    )
    containers = docker_client.containers.list()
    for container in containers:
        tesseract_vals = _get_tesseract_env_vals(container)
        if tesseract_vals:
            table.add_row(
                container.id[:12],
                tesseract_vals["TESSERACT_NAME"],
                tesseract_vals["TESSERACT_VERSION"],
                f"{container.host_ip}:{container.host_port}",
                container.name,
                tesseract_vals.get("TESSERACT_DESCRIPTION", "").replace("\\n", " "),
            )
    RichConsole().print(table)


def _get_tesseract_env_vals(
    docker_asset: Image | Container,
) -> dict:
    """Convert Tesseract environment variables from list to dictionary."""
    env_vals = [s for s in docker_asset.attrs["Config"]["Env"] if "TESSERACT_" in s]
    return dict(item.split("=", maxsplit=1) for item in env_vals)


def _get_tesseract_network_meta(container: Container) -> dict:
    """Retrieve network addresses from container."""
    network_meta = {}
    docker_network_ips = container.docker_network_ips
    if docker_network_ips:
        for network_name, ip in docker_network_ips.items():
            network_meta[network_name] = {
                "ip": ip,
                "port": container.api_port,
            }
    return network_meta


@app.command("apidoc")
@engine.needs_docker
def apidoc(
    image_name: Annotated[
        str,
        typer.Argument(..., help="Tesseract image name"),
    ],
    browser: Annotated[
        bool,
        typer.Option(help="Open the browser after serving the OpenAPI schema"),
    ] = True,
) -> None:
    """Serve the OpenAPI schema for a Tesseract image."""
    host_ip = "127.0.0.1"
    container_name, container = engine.serve(image_name, host_ip=host_ip)
    try:
        url = f"http://{host_ip}:{container.host_port}/docs"
        logger.info(f"Serving OpenAPI docs for Tesseract {image_name} at {url}")
        logger.info("  Press Ctrl+C to stop")
        if browser:
            webbrowser.open(url)
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            return
    finally:
        engine.teardown(container_name)


def _display_container_meta(container: Container) -> dict:
    """Display container metadata.

    Returns a dictionary {name: container_name, port: host_port, ip: host_ip}.
    """
    logger.info(f"Container ID: {container.id}")
    logger.info(f"Name: {container.name}")
    entrypoint = container.attrs["Config"]["Entrypoint"]
    logger.info(f"Entrypoint: {entrypoint}")
    host_port = container.host_port
    host_ip = container.host_ip
    logger.info(f"View Tesseract: http://{host_ip}:{host_port}/docs")
    network_meta = _get_tesseract_network_meta(container)
    if container.host_debugpy_port:
        logger.info(
            f"Debugpy server listening at http://{host_ip}:{container.host_debugpy_port}"
        )

    return {
        "name": container.name,
        "port": host_port,
        "ip": host_ip,
        "networks": network_meta,
    }


@app.command("teardown")
@engine.needs_docker
def teardown(
    container_names: Annotated[
        list[str] | None,
        typer.Argument(..., help="Tesseract container names"),
    ] = None,
    tear_all: Annotated[
        bool,
        typer.Option(
            "--all",
            help="Tear down all Tesseracts currently being served.",
        ),
    ] = False,
) -> None:
    """Tear down one or more Tesseracts that were previously started with `tesseract serve`.

    One or more Tesseract container names must be specified unless `--all` is set.
    """
    if not container_names and not tear_all:
        raise typer.BadParameter(
            "Either container names or --all flag must be provided",
            param_hint="container_names",
        )

    if container_names and tear_all:
        raise typer.BadParameter(
            "Either container names or --all flag must be provided, but not both",
            param_hint="container_names",
        )

    try:
        if not container_names:
            container_names = []  # Pass in empty list if no container_names are provided.
        engine.teardown(container_names, tear_all=tear_all)
    except ValueError as ex:
        raise UserError(
            f"Input error occurred while tearing down Tesseracts: {ex}"
        ) from ex
    except RuntimeError as ex:
        raise UserError(
            f"Internal Docker error occurred while tearing down Tesseracts: {ex}"
        ) from ex
    except NotFound as ex:
        raise UserError(
            f"Tesseract container not found: {ex}\n"
            "Use `tesseract ps` to list running containers."
        ) from ex


def _sanitize_error_output(error_output: str, tesseract_image: str) -> str:
    """Remove references to tesseract-runtime and unavailable commands from error output."""
    # Replace references to tesseract-runtime with tesseract run
    error_output = re.sub(
        r"Try 'tesseract-runtime",
        f"Try 'tesseract run {tesseract_image}",
        error_output,
    )

    error_output = re.sub(
        r"Usage: tesseract-runtime",
        f"Usage: tesseract run {tesseract_image}",
        error_output,
    )

    # Hide commands in help strings that users are not supposed to use via tesseract run
    error_output = re.sub(
        r"^│\s+(serve|health)\s+.*?$\n",
        "",
        error_output,
        flags=re.MULTILINE,
    )

    return error_output


CmdChoices = make_choice_enum("Cmd", sorted(POSSIBLE_CMDS))


def _extract_cli_config(
    test_spec: dict,
    base_dir: Path,
) -> tuple[str | None, list[str], str | None]:
    """Extracts and resolve (input_path, volume_mounts, user) from a parsed test spec."""
    cli_config = test_spec.get("cli_config") or {}

    if (input_path := cli_config.get("input_path")) and not Path(
        input_path
    ).is_absolute():
        input_path = str(base_dir / input_path)

    from tesseract_core.sdk.engine import _split_volume_spec

    volume_mounts = []
    for vol_mount in cli_config.get("volume_mounts") or []:
        source = _split_volume_spec(vol_mount)[0]
        if not Path(source).is_absolute():
            volume_mounts.append(str(base_dir / vol_mount))
        else:
            volume_mounts.append(vol_mount)

    user = cli_config.get("user")

    return input_path, volume_mounts, user


@app.command(
    "run",
    # We implement --help manually to forward the help of the Tesseract container
    add_help_option=False,
    epilog=(
        "For more information about a specific Tesseract, try `tesseract run <tesseract-name> <cmd> --help`.\n"
        "For example, `tesseract run helloworld apply --help`.\n"
    ),
)
@engine.needs_docker
def run_container(
    tesseract_image: Annotated[
        str | None,
        typer.Argument(
            help="Tesseract image name", metavar="TESSERACT_IMAGE", show_default=False
        ),
    ] = None,
    cmd: Annotated[
        CmdChoices | None,
        typer.Argument(
            help=f"Tesseract command to run, must be one of {sorted(POSSIBLE_CMDS)}",
            metavar="CMD",
            show_default=False,
        ),
    ] = None,
    payload: Annotated[
        str | None,
        typer.Argument(
            help=(
                "Optional payload to pass to the Tesseract command. "
                "This can be a JSON string or an @ prefixed path to a JSON file."
            ),
            show_default=False,
        ),
    ] = None,
    input_path: Annotated[
        str | None,
        typer.Option(
            "--input-path",
            "-i",
            help=(
                "Input path to read input files from, such as local directory or S3 URI "
                "(may be anything supported by fsspec)."
            ),
        ),
    ] = None,
    output_path: Annotated[
        str | None,
        typer.Option(
            "--output-path",
            "-o",
            help=(
                "Output path to write output files to, such as local directory or S3 URI "
                "(may be anything supported by fsspec)."
            ),
        ),
    ] = None,
    output_format: Annotated[
        OutputFormatChoices | None,
        typer.Option(
            "--output-format",
            "-f",
            help=("Output format to use for the Tesseract."),
        ),
    ] = None,
    output_file: Annotated[
        str | None,
        typer.Option(
            "--output-file",
            help=(
                "Output filename to write the result to (relative to output path). "
                "If not set, results will be written to stdout."
            ),
        ),
    ] = None,
    volume: Annotated[
        list[str] | None,
        typer.Option(
            "-v",
            "--volume",
            help="Bind mount a volume, in Docker format: source:target.",
            metavar="source:target",
            show_default=False,
        ),
    ] = None,
    gpus: Annotated[
        list[str] | None,
        typer.Option(
            "--gpus",
            metavar="'all' | int",
            help=(
                "IDs of host GPUs to make available in the tesseract. "
                "You can use all GPUs via `--gpus all` or pass (multiple) IDs: `--gpus 0 --gpus 1`."
            ),
        ),
    ] = None,
    environment: Annotated[
        list[str] | None,
        typer.Option(
            "--env",
            "-e",
            help="Set environment variables in the Tesseract container, in Docker format: key=value.",
            metavar="key=value",
            show_default=False,
        ),
    ] = None,
    network: Annotated[
        str | None,
        typer.Option(
            "--network",
            help="Network to use for the Tesseract container, analogous to Docker's --network option. "
            "For example, 'host' uses the host system's network. Alternatively, you can create a custom "
            "network with `docker network create <network-name>` and use it here.",
            show_default=False,
        ),
    ] = None,
    user: Annotated[
        str | None,
        typer.Option(
            "--user",
            help=(
                "User to run the Tesseract as e.g. '1000' or '1000:1000' (uid:gid). "
                "Defaults to the current user."
            ),
        ),
    ] = None,
    memory: Annotated[
        str | None,
        typer.Option(
            "--memory",
            "-m",
            help=(
                "Memory limit for the container (e.g., '512m', '2g'). "
                "Minimum allowed value is 6m (6 megabytes)."
            ),
        ),
    ] = None,
    docker_args: Annotated[
        str | None,
        typer.Option(
            "--docker-args",
            help=(
                "Additional arguments to pass to the underlying container runtime (e.g., Docker). "
                "Example: --docker-args '--shm-size=1g --cpus=2'"
            ),
            metavar="ARGS",
            show_default=False,
        ),
    ] = None,
    runtime_args: Annotated[
        str | None,
        typer.Option(
            "--runtime-args",
            help=(
                "Additional arguments to pass to the `tesseract-runtime` command inside the container. "
                "Example: --runtime-args '--seed=42 --eps=1e-5' to pass optional arguments to "
                "`tesseract-runtime check-gradients`."
            ),
            metavar="ARGS",
            show_default=False,
        ),
    ] = None,
    profiling: Annotated[
        bool,
        typer.Option(
            "--profiling",
            help="Enable profiling to measure execution time of functions.",
        ),
    ] = False,
    tracing: Annotated[
        bool,
        typer.Option(
            "--tracing",
            help="Enable tracing for detailed debug output.",
        ),
    ] = False,
    debug: Annotated[
        bool,
        typer.Option(
            "--debug",
            help=(
                "Enable debug mode. This starts a debugpy server in the Tesseract and "
                "blocks until a debugger attaches to the forwarded port. "
                "WARNING: This may expose sensitive information, use with caution (and never in production)."
            ),
        ),
    ] = False,
    invoke_help: Annotated[
        bool,
        typer.Option(
            "--help",
            "-h",
            help="Show help for the Tesseract command.",
        ),
    ] = False,
) -> None:
    """Execute a command in a Tesseract image.

    This command starts a container from the given image, executes the command
    in it, and removes the container afterwards.

    To execute a command without building an image, use
    `tesseract from-source <cmd> <path>` instead.
    """
    cmd: str | None = _enum_to_val(cmd)
    output_format: str | None = _enum_to_val(output_format)

    if not tesseract_image:
        if invoke_help:
            get_current_context().get_help()
            return
        raise typer.BadParameter(
            "Tesseract image name is required.",
            param_hint="TESSERACT_IMAGE",
        )

    if not cmd:
        if invoke_help:
            get_current_context().get_help()
            return
        else:
            error_string = f"Command is required. Are you sure your Tesseract image name is `{tesseract_image}`?"
            raise typer.BadParameter(error_string, param_hint="CMD")

    if cmd == "serve":
        raise typer.BadParameter(
            "You should not serve tesseracts via `tesseract run <tesseract-name> serve`. "
            "Use `tesseract serve <tesseract-name>` instead.",
            param_hint="CMD",
        )

    parsed_environment = {}
    if environment is not None:
        try:
            parsed_environment = {
                item.split("=", maxsplit=1)[0]: item.split("=", maxsplit=1)[1]
                for item in environment
            }
        except Exception as ex:
            raise typer.BadParameter(
                "Environment variables must be in the format 'key=value'.",
                param_hint="env",
            ) from ex

    # Add profiling and tracing flags as environment variables
    if profiling:
        parsed_environment["TESSERACT_PROFILING"] = "1"
    if tracing:
        parsed_environment["TESSERACT_TRACING"] = "1"

    args = []
    if invoke_help:
        args.append("--help")

    # Add runtime_args before payload so they appear as options to the command
    if runtime_args:
        args.extend(shlex.split(runtime_args))

    if payload is not None:
        args.append(payload)

    # For test command, extract cli_config from test spec if available
    # This allows test specs to be self-contained without requiring manual -i/-o flags
    if cmd == "test" and payload is not None:
        if payload.startswith("@"):
            test_spec_path = Path(payload.lstrip("@")).resolve()
            try:
                with open(test_spec_path) as f:
                    test_spec = json.load(f)
            except (OSError, json.JSONDecodeError):
                test_spec = {}
            base_dir = test_spec_path.parent
        else:
            try:
                test_spec = json.loads(payload)
            except json.JSONDecodeError:
                test_spec = {}
            base_dir = Path.cwd()

        config_input_path, config_volume_mounts, config_user = _extract_cli_config(
            test_spec, base_dir
        )
        if input_path is None:
            input_path = config_input_path
        if volume is None:
            volume = config_volume_mounts
        if user is None:
            user = config_user

    try:
        result_out, result_err = engine.run_tesseract(
            tesseract_image,
            cmd,
            args,
            volumes=volume,
            input_path=input_path,
            output_path=output_path,
            output_format=output_format,
            output_file=output_file,
            gpus=gpus,
            environment=parsed_environment,
            network=network,
            user=user,
            memory=memory,
            docker_args=shlex.split(docker_args) if docker_args else None,
            # `--debug` is meaningless when only forwarding `--help`, and would
            # otherwise block waiting for a debugger on a help invocation.
            debug=debug and not invoke_help,
            # The help is echoed below once cleaned up, so it is not streamed as well.
            stream_logs=False if invoke_help else logger.info,
        )

    except ImageNotFound as e:
        raise UserError(
            "Tesseract image not found. "
            f"Are you sure your tesseract image name is {tesseract_image}?\n\n{e}"
        ) from e

    except ContainerError as e:
        msg = e.stderr.decode("utf-8").strip()
        if "No such command" in msg:
            error_string = f"Error running Tesseract '{tesseract_image}' \n\n Error: Unimplemented command '{cmd}'.  "
        else:
            loglevel = logging.getLogger("tesseract").handlers[0].level
            error_string = "Error running Tesseract."
            if loglevel <= logging.INFO and not invoke_help:
                # Errors already streamed via logger.info, don't repeat them
                pass
            elif loglevel <= logging.ERROR:
                # Re-emit errors at error level so they're visible
                logger.error(msg)
            else:
                # Logs are squelched, tell user how to see them
                error_string = (
                    "Error running Tesseract. "
                    "Run with `--loglevel info` for more details."
                )

        raise UserError(error_string) from e

    if invoke_help:
        result_err = _sanitize_error_output(result_err, tesseract_image)
        typer.echo(result_err, err=True, nl=False)

    # Logs have already been streamed to stderr, just output stdout (the result)
    typer.echo(result_out, nl=False)


SourcePathArgument = Annotated[
    Path,
    typer.Argument(
        help=(
            "The Tesseract's source directory, or the path to its "
            "`tesseract_api.py`. The directory must also contain "
            "`tesseract_config.yaml`."
        ),
        metavar="PATH",
        show_default=False,
    ),
]

NoSyncOption = Annotated[
    bool,
    typer.Option(
        "--no-sync",
        help=(
            "Use the Tesseract's environment as it is, without building or "
            "updating it. Fails if there is none."
        ),
    ),
]


def _build_venv(path: Path, *, sync: bool = True, clear: bool = False) -> Path:
    """Build or reuse a Tesseract's environment, reporting failures as user errors."""
    try:
        return engine.build_venv(path, sync=sync, clear=clear)
    except RuntimeError as e:
        # Missing installers and failed installs; their messages say what to do.
        raise UserError(str(e)) from e


@app.command("build-venv")
def build_venv(
    src: SourcePathArgument,
    check: Annotated[
        bool,
        typer.Option(
            "--check",
            help=(
                "Only check whether the environment exists and is up to date, "
                "exiting with a non-zero code if not. Builds nothing."
            ),
        ),
    ] = False,
    clear: Annotated[
        bool,
        typer.Option(
            "--clear",
            help="Rebuild the environment from scratch, even if it is up to date.",
        ),
    ] = False,
) -> None:
    """Build a Tesseract's Python environment on this host, without Docker.

    This is the environment `tesseract from-source` and `Tesseract.from_source`
    run the Tesseract in: its requirements plus the Tesseract runtime, built from
    `tesseract_config.yaml` into `.tesseract-venv` next to `tesseract_api.py`.
    An environment that is up to date is left as it is, and one that is out of
    date (because the requirements, build settings or Tesseract runtime changed)
    is rebuilt.

    Prints the path to the environment's Python interpreter.
    """
    if check and clear:
        raise typer.BadParameter("--check and --clear cannot be used together.")

    if check:
        from .venv_provision import managed_env_status

        dest, up_to_date = managed_env_status(engine.resolve_api_path(src))
        if not up_to_date:
            raise UserError(
                f"The environment at {dest} is missing or out of date. "
                f"Build it with `tesseract build-venv {src}`."
            )
        typer.echo(engine.build_venv(src, sync=False))
        return

    typer.echo(_build_venv(src, clear=clear))


def _runtime_option_params() -> list[inspect.Parameter]:
    """The runtime's global options, as parameters of `tesseract from-source`.

    Derived from the runtime config, like the options of `tesseract-runtime`
    itself, so that the two cannot drift apart. They are only passed through:
    the runtime validates them, so here it is enough to know which ones are
    flags, which take a value, and which can be repeated.
    """
    from tesseract_core.runtime.config import RuntimeConfig

    params = []
    for name, field in RuntimeConfig.model_fields.items():
        if name == "api_path":
            continue  # That is PATH.
        annotation = field.annotation
        if get_origin(annotation) in (Union, UnionType):
            (annotation,) = (a for a in get_args(annotation) if a is not type(None))

        metavar = None
        if annotation is bool:
            option_type, default = bool, False
        elif get_origin(annotation) is tuple:
            option_type, default = list[str] | None, None
            (item,) = (a for a in get_args(annotation) if a is not Ellipsis)
            if get_origin(item) is Literal:
                metavar = "<" + "|".join(get_args(item)) + ">"
        else:
            option_type, default = str | None, None
            if get_origin(annotation) is Literal:
                metavar = "<" + "|".join(get_args(annotation)) + ">"

        flag = "--" + name.replace("_", "-")
        params.append(
            inspect.Parameter(
                name,
                inspect.Parameter.KEYWORD_ONLY,
                default=default,
                annotation=Annotated[
                    option_type,
                    typer.Option(
                        flag,
                        help="Passed on to `tesseract-runtime`.",
                        metavar=metavar,
                        show_default=False,
                        rich_help_panel="Runtime options",
                    ),
                ],
            )
        )
    return params


def _runtime_option_tokens(options: dict[str, Any]) -> list[str]:
    """Turn the given runtime options back into `tesseract-runtime` arguments."""
    tokens = []
    for name, value in options.items():
        flag = "--" + name.replace("_", "-")
        if value is True:
            tokens.append(flag)
        elif isinstance(value, list):
            for item in value:
                tokens += [flag, item]
        elif value not in (None, False):
            tokens += [flag, value]
    return tokens


def _exec_from_source(
    path: Annotated[
        str,
        typer.Argument(
            help="The Tesseract's source directory, or its `tesseract_api.py`.",
            metavar="PATH",
            show_default=False,
        ),
    ],
    args: Annotated[
        list[str] | None,
        typer.Argument(
            help="Passed on to the `tesseract-runtime` command as they are.",
            metavar="ARGS",
            show_default=False,
        ),
    ] = None,
    **runtime_options: Any,
) -> None:
    """Run the `tesseract-runtime` command of the same name, in the Tesseract's own environment.

    See `tesseract from-source CMD PATH --help` for what the command takes on
    this Tesseract.
    """
    from .local_client import exec_runtime

    ctx = get_current_context()
    api_path = engine.resolve_api_path(path)
    python_executable = _build_venv(api_path, sync=not ctx.parent.obj["no_sync"])
    # The runtime takes its global options before the command only.
    exec_runtime(
        api_path,
        [*_runtime_option_tokens(runtime_options), ctx.info_name, *(args or [])],
        python_executable,
    )


_exec_from_source.__signature__ = inspect.Signature(
    [
        *list(inspect.signature(_exec_from_source).parameters.values())[:2],
        *_runtime_option_params(),
    ]
)


class _PassthroughCommand(typer.core.TyperCommand):
    """Pick the runtime options out of what follows PATH, and pass on the rest."""

    def parse_args(self, ctx: typer.Context, args: list[str]) -> list[str]:
        # `CMD PATH --help` is the runtime's help for CMD, so leave it in ARGS
        # rather than letting this command take it as its own.
        if any(arg in ctx.help_option_names for arg in args[1:]):
            ctx.allow_interspersed_args = False
        return super().parse_args(ctx, args)


# Built once with Typer, so that it parses, reports errors and renders help
# like every other command, and handed out under whatever name was asked for.
_passthrough_template_app = typer.Typer(add_completion=False)
_passthrough_template_app.command(
    cls=_PassthroughCommand,
    # Runtime options are taken from anywhere after CMD; everything else
    # (the command's own options and payload) is passed on in order.
    context_settings={"allow_interspersed_args": True, "ignore_unknown_options": True},
)(_exec_from_source)
_PASSTHROUGH_TEMPLATE = typer.main.get_command(_passthrough_template_app)


class _FromSourceGroup(typer.core.TyperGroup):
    """Accept any command name, and pass it on to `tesseract-runtime`.

    Which commands a Tesseract has is only known to its own runtime (e.g.
    `jacobian` only exists if the Tesseract implements it), so nothing is
    checked here: an unknown command is reported by the runtime.
    """

    def list_commands(self, ctx: typer.Context) -> list[str]:
        # Documented in the group's help instead; listing them would repeat
        # the same passthrough help for every command.
        return []

    def get_command(self, ctx: typer.Context, cmd_name: str) -> Any:
        command = copy.copy(_PASSTHROUGH_TEMPLATE)
        command.name = cmd_name
        return command


from_source_app = typer.Typer(
    name="from-source",
    cls=_FromSourceGroup,
    no_args_is_help=True,
    subcommand_metavar="CMD PATH [ARGS]...",
    help=(
        "Run a Tesseract from its source, without Docker.\n\n"
        "`tesseract from-source CMD PATH [ARGS]...` is shorthand for "
        "`tesseract-runtime [RUNTIME_OPTIONS] CMD [ARGS]...` run "
        "in the Tesseract's own environment, with `TESSERACT_API_PATH` pointing "
        "at PATH: its source directory, or its `tesseract_api.py`. The "
        "environment (the Tesseract's requirements plus the Tesseract runtime) "
        "is built the first time it is needed and whenever its requirements "
        "change; see `tesseract build-venv`.\n\n"
        "CMD is any `tesseract-runtime` command, such as `apply`, `jacobian`, "
        "`check-gradients`, `test`, `openapi-schema` or `serve`. Run "
        "`tesseract from-source CMD PATH --help` for what a command takes on "
        "this Tesseract. Runtime options (such as `--output-format`) go after "
        "PATH; `tesseract from-source CMD --help` lists them.\n\n"
        "Unlike a container, the Tesseract is not isolated: it shares this "
        "host's filesystem, network and user."
    ),
    epilog=(
        "Examples:\n\n"
        "  tesseract from-source apply examples/vectoradd @inputs.json\n\n"
        "  tesseract from-source apply examples/vectoradd @inputs.json --output-format json+base64\n\n"
        "  tesseract from-source serve examples/vectoradd --port 8080\n\n"
        "  tesseract from-source apply examples/vectoradd --help"
    ),
)
app.add_typer(from_source_app)


@from_source_app.callback()
def _from_source_callback(ctx: typer.Context, no_sync: NoSyncOption = False) -> None:
    ctx.obj = {"no_sync": no_sync}


# List `build-venv` next to `build` in --help, rather than in definition order.
_build_venv_command = next(c for c in app.registered_commands if c.name == "build-venv")
app.registered_commands.remove(_build_venv_command)
app.registered_commands.insert(
    next(i for i, c in enumerate(app.registered_commands) if c.name == "build") + 1,
    _build_venv_command,
)


def entrypoint() -> NoReturn:
    """Entrypoint for the Tesseract CLI."""
    try:
        result = app()
    except UserError as e:
        if state.print_user_error_tracebacks:
            # Do not print the exception here since it's part of the traceback
            logger.exception("UserError occurred, traceback:")
        else:
            # Prints only the error message without traceback
            logger.error(str(e), exc_info=False)
        result = 1
    except Exception:
        logger.critical("Uncaught error", exc_info=True)
        result = 2

    if result > 0:
        logger.critical("Aborting")

    raise SystemExit(result)


if __name__ == "__main__":
    entrypoint()
