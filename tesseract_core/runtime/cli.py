# Copyright 2025 Pasteur Labs. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""This module provides a command-line interface for interacting with the Tesseract runtime."""

import argparse
import copy
import difflib
import inspect
import io
import multiprocessing
import os
import sys
import threading
import time
import webbrowser
from collections.abc import Callable, Iterable
from enum import Enum
from pathlib import Path
from textwrap import dedent
from types import UnionType
from typing import (
    Annotated,
    Any,
    Literal,
    NoReturn,
    Union,
    get_args,
    get_origin,
)

import requests
import typer
from pydantic import BaseModel, ValidationError
from pydantic_core import from_json

# typer vendors its own click (and does not depend on click), so these names
# must come from the click typer actually runs, not from a separately installed one.
from typer._click.core import Context
from typer._click.exceptions import BadParameter, NoSuchOption, UsageError

import tesseract_core.runtime.experimental
from tesseract_core.runtime.config import RuntimeConfig, get_config, update_config
from tesseract_core.runtime.core import (
    check_tesseract_api,
    create_endpoints,
    get_tesseract_api,
    redirect_fd,
    use_utf8_stdio,
)
from tesseract_core.runtime.cuda.api import validate_gpu_transport_config
from tesseract_core.runtime.file_interactions import (
    output_to_bytes,
    read_from_path,
    write_to_path,
)
from tesseract_core.runtime.mpa import start_run
from tesseract_core.runtime.profiler import Profiler
from tesseract_core.runtime.serve import create_rest_api
from tesseract_core.runtime.serve import serve as serve_
from tesseract_core.runtime.testing.finite_differences import (
    CheckGradientsSpec,
    run_gradient_check,
)
from tesseract_core.runtime.validation_errors import reword_message

CONFIG_FIELDS = {
    str(field_name): field.annotation
    for field_name, field in RuntimeConfig.model_fields.items()
}


def make_choice_enum(name: str, choices: Iterable[str]) -> type[Enum]:
    """Create a choice enum for Typer."""
    return Enum(name, [(choice.upper(), choice) for choice in choices], type=str)


def _enum_to_val(val: Any) -> Any:
    """Convert an Enum value to its raw representation."""
    if isinstance(val, Enum):
        return val.value
    return val


class RuntimeTyperGroup(typer.core.TyperGroup):
    """A Typer group that accepts its options after the command too.

    The two context settings on `app` do the main work, with no custom class:
    `allow_interspersed_args` lets click take the group's options from anywhere,
    and `ignore_unknown_options` passes the rest on to the command in order.
    Left to click alone, though, those settings get three cases wrong, which
    the methods below put right:

    - `apply --help` shows the group's help rather than `apply`'s, because the
      group takes `--help` from anywhere too (`parse_args`).
    - `apply --help` doesn't list the global options, although they may now
      follow the command, and `apply --output-path out --help` fails with
      "No such option" (`get_command`).
    - `--bogus apply` reports "No such command '--bogus'", because the unknown
      option is passed on as if it were the command (`resolve_command`).

    Each case has a test in tests/runtime_tests/test_runtime_cli.py.
    """

    def parse_args(self, ctx: Context, args: list[str]) -> list[str]:
        """Parse the arguments, leaving `CMD --help` to the command."""
        if any(arg in ctx.help_option_names for arg in args):
            ctx.allow_interspersed_args = False
        return super().parse_args(ctx, args)

    def get_command(self, ctx: Context, cmd_name: str) -> Any:
        """Get a command, listing the group's options in its help as well."""
        command = super().get_command(ctx, cmd_name)
        if command is None:
            return None
        # They may be given after the command, so `CMD --help` shows them too.
        # Only shown: the group takes their values, so the command never sees
        # them, except when parsing falls back to the usual order for --help.
        shown = []
        for param in self.get_params(ctx):
            if param.name in CONFIG_FIELDS:
                param = copy.copy(param)
                param.expose_value = False
                param.rich_help_panel = "Global options"
                shown.append(param)
        command = copy.copy(command)
        command.params = [*command.params, *shown]
        return command

    def resolve_command(
        self, ctx: Context, args: list[str]
    ) -> tuple[str | None, Any, list[str]]:
        """Resolve the command, reporting an unknown option before it as an option."""
        # Unknown options are passed on, so one before the command would
        # otherwise be reported as "No such command '--bogus'".
        if args and args[0].startswith("-"):
            options = [opt for param in self.get_params(ctx) for opt in param.opts]
            raise NoSuchOption(
                args[0],
                possibilities=difflib.get_close_matches(args[0], options),
                ctx=ctx,
            )
        return super().resolve_command(ctx, args)


app = typer.Typer(
    name="tesseract-runtime",
    cls=RuntimeTyperGroup,
    no_args_is_help=True,
    help="Invoke the Tesseract runtime. Options may be given before or after the command.",
    invoke_without_command=True,
    context_settings={
        "help_option_names": ["-h", "--help"],
        "allow_interspersed_args": True,
        "ignore_unknown_options": True,
    },
)


def _prettify_docstring(docstr: str) -> str:
    """Enforce consistent indentation level of docstrings."""
    # First line is not indented, the rest is -> leads to formatting issues
    docstring_lines = docstr.split("\n")
    dedented_lines = dedent("\n".join(docstring_lines[1:]))
    return "\n".join([docstring_lines[0].lstrip(), dedented_lines])


def _format_validation_error(error: ValidationError, schema: type[BaseModel]) -> str:
    """Render a payload validation error as one plain line per problem.

    Each line names the location of the offending value and what is wrong with it.
    The input value itself is left out: it is what the caller just sent, and may be
    large (an encoded array, a file's contents).
    """
    count = error.error_count()
    lines = [f"Invalid inputs ({count} validation error{'s' if count != 1 else ''}):"]
    for err in error.errors(include_url=False, include_input=False):
        location = ".".join(str(part) for part in err["loc"]) or "<payload>"
        message = reword_message(err, schema).replace("\n", "\n    ")
        lines.append(f"  {location}: {message}")
    return "\n".join(lines)


def _parse_payload(value: Any) -> dict[str, Any]:
    """Callback to parse Tesseract input arguments provided in the CLI."""
    if not isinstance(value, str):
        # Passthrough, probably a default value
        return value

    if value.startswith("@"):
        try:
            value = read_from_path(value[1:]).decode("utf-8")
        except Exception as e:
            raise BadParameter(f"Could not read data from path {value}.") from e

    # Use pydantic from_json here because it is much faster, and the payload may be large.
    try:
        return from_json(value)
    except ValueError as e:
        raise BadParameter(f"Could not parse payload as JSON: {e}") from e


def _parse_eps_for(values: list[str]) -> dict[str, float]:
    """Parse ``--eps-for PATH=VALUE`` options into per-input step sizes."""
    overrides: dict[str, float] = {}
    for item in values:
        path, sep, raw = item.partition("=")
        if not sep or not path:
            raise BadParameter(
                f"Invalid --eps-for value {item!r}, expected PATH=VALUE."
            )
        try:
            overrides[path] = float(raw)
        except ValueError as e:
            raise BadParameter(
                f"Invalid --eps-for step size for {path!r}: {raw!r} is not a number."
            ) from e
    return overrides


def make_callback() -> Callable:
    """Create a callback function for the Tesseract runtime CLI.

    This function dynamically generates a callback function that can be used with the Typer CLI
    that includes all configuration fields as options.
    """

    def main_callback(**kwargs: Any) -> None:
        """Invoke the Tesseract runtime.

        The Tesseract runtime can be configured via environment variables; for example,
        ``export TESSERACT_RUNTIME_PORT=8080`` sets the port to use for ``tesseract serve`` to 8080.
        """
        # Absent options are None, or empty if repeatable
        given = {key: val for key, val in kwargs.items() if val not in (None, (), [])}
        try:
            update_config(**{key: _enum_to_val(val) for key, val in given.items()})
        except ValidationError as e:
            error = e.errors()[0]
            option = "--" + str(error["loc"][0]).replace("_", "-")
            message = error.get("ctx", {}).get("error", error["msg"])
            raise UsageError(
                f"Invalid value {error['input']!r} for '{option}': {message}"
            ) from e

    params = []
    for field_name, field_type in CONFIG_FIELDS.items():
        if field_name == "api_path":
            # Too late to configure here, as the API path is needed to load the Tesseract API
            continue

        # TODO: The Union unwrap + Literal-to-enum conversion below only exists
        # because our minimal supported Typer (typer>=0.16 in pyproject.toml)
        # can't handle `Literal` types and raises "Type not yet supported".
        # Once the minimal Typer is bumped to a version with native `Literal`
        # support, this whole branch can be removed.
        #
        # Unwrap Optional[...] (i.e. `X | None`) to inspect the inner type;
        # since all options default to None, optionality is already handled
        # and we only need the concrete type for Typer.
        if get_origin(field_type) in (Union, UnionType):
            non_none_args = [
                arg for arg in get_args(field_type) if arg is not type(None)
            ]
            if len(non_none_args) == 1:
                field_type = non_none_args[0]

        if get_origin(field_type) is Literal:
            field_type = make_choice_enum(f"{field_name}Choices", get_args(field_type))

        metavar = None
        if get_origin(field_type) is tuple:
            # Tuples are repeatable string options that the config splits at
            # commas, so a comma-separated environment variable works too. The
            # metavar lists any choices in the help.
            item_type = get_args(field_type)[0]
            if get_origin(item_type) is Literal:
                metavar = "<" + "|".join(get_args(item_type)) + ">"
            field_type = list[str]

        if get_origin(field_type) is dict:
            # Dicts are parsed as strings
            field_type = str

        params.append(
            inspect.Parameter(
                field_name,
                inspect.Parameter.KEYWORD_ONLY,
                default=None,
                annotation=Annotated[
                    field_type,
                    typer.Option(
                        "--" + field_name.replace("_", "-"),
                        help=f"Overwrite the `{field_name}` config option.",
                        show_default=False,
                        metavar=metavar,
                    ),
                ],
            )
        )
    main_callback.__signature__ = inspect.Signature(
        parameters=params,
        return_annotation=None,
    )
    return main_callback


main_callback = make_callback()
app.callback()(main_callback)


def _schema_to_docstring(schema: Any, current_indent: int = 0) -> str:
    """Convert a Pydantic schema to a human-readable docstring."""
    docstring = []
    indent = " " * current_indent

    if not hasattr(schema, "model_fields"):
        return ""

    is_root = schema.model_fields.keys() == {"root"}

    for field, field_info in schema.model_fields.items():
        if is_root:
            docline = f"{indent}{field_info.description}"
        else:
            docline = f"{indent}{field}: {field_info.description}"

        if (
            field_info.default is not None
            and str(field_info.default) != "PydanticUndefined"
        ):
            docline = f"{docline} [default: {field_info.default}]"

        docstring.append(docline)

        if hasattr(field_info.annotation, "model_fields"):
            docstring.append(
                _schema_to_docstring(field_info.annotation, current_indent + 4)
            )

    return "\n".join(docstring)


_DEBUGPY_TRANSIENT_ERRORS = (
    "error retrieving adapter endpoints",
    "timed out waiting for adapter to connect",
)
_DEBUGPY_LISTEN_ATTEMPTS = 3
_DEBUGPY_RETRY_DELAY = 0.2


def _start_debug_server(wait_for_client: bool, host: str, port: int) -> None:
    """Start a debugpy server for remote debugging.

    The long-running ``serve`` command launches a non-blocking server that a
    debugger can attach to at any time. One-shot commands instead attach early in
    ``main`` (before the Tesseract API is imported, so module-level code can be
    debugged too) and block until a client connects, since they would otherwise
    finish before there is a chance to attach.

    Args:
        wait_for_client: If True, block until a debugger attaches.
        host: Address to bind, e.g. "127.0.0.1" for debuggers on this machine
            only, "0.0.0.0" for any. WARNING: Whoever connects to the debugger
            can run arbitrary code, use with caution.
        port: Port to bind, must be unique per host/container.
    """
    # Python 3.11+ freezes stdlib bootstrap modules, which makes debugpy print a
    # noisy "frozen modules" warning (it could only ever miss breakpoints inside
    # those frozen modules, never in user code). Skip the validation check.
    os.environ.setdefault("PYDEVD_DISABLE_FILE_VALIDATION", "1")

    # T100 flags debugpy as a leftover breakpoint; here attaching a debugger is the
    # feature itself (`--debug`), not a stray trace.
    import debugpy  # noqa: T100

    # Retry transient adapter startup failures (e.g. adapter dying before
    # writing its endpoints JSON, or timing out on connect). debugpy only sets
    # listen.called on success, so retrying in-process is safe. Non-transient
    # errors (such as port conflicts) propagate immediately.
    for attempt in range(1, _DEBUGPY_LISTEN_ATTEMPTS + 1):
        try:
            debugpy.listen((host, port))  # noqa: T100
            break
        except RuntimeError as exc:
            msg = str(exc).lower()
            is_transient = any(marker in msg for marker in _DEBUGPY_TRANSIENT_ERRORS)
            if not is_transient or attempt == _DEBUGPY_LISTEN_ATTEMPTS:
                raise
            time.sleep(_DEBUGPY_RETRY_DELAY * attempt)
    # Report the address actually bound. Callers that remap it (a container
    # publishing it on a different host port) report the reachable address
    # themselves; this is the only report when there is no remapping.
    #
    # WARNING: the SDK parses this line to check a container honoured the port it
    # was given -- see `_warn_if_debugger_unreachable` in tesseract_core/sdk/engine.py.
    # Reformatting it will make that check miss and warn about a working setup.
    print(
        f"Debugger listening on {host}:{port}",
        file=sys.stderr,
        flush=True,
    )
    if wait_for_client:
        print(
            "Debug mode enabled, waiting for debugger to attach...",
            file=sys.stderr,
            flush=True,
        )
        debugpy.wait_for_client()  # noqa: T100
        print("Debugger attached, resuming execution.", file=sys.stderr, flush=True)


@app.command("check")
def check() -> None:
    """Check whether the Tesseract API is valid."""
    api_module = get_tesseract_api()
    check_tesseract_api(api_module)
    typer.echo("✅ Tesseract API check successful ✅")


@app.command("check-gradients")
def check_gradients(
    payload: Annotated[
        str,
        typer.Argument(
            help="JSON payload to pass to the Tesseract API. If prefixed with '@', it is treated as a file path.",
            metavar="JSON_PAYLOAD",
            show_default=False,
        ),
    ],
    input_paths: Annotated[
        list[str] | None,
        typer.Option(
            "--input-paths",
            help="Paths to differentiable inputs to check gradients for.",
            show_default="check all",
        ),
    ] = None,
    output_paths: Annotated[
        list[str] | None,
        typer.Option(
            "--output-paths",
            help="Paths to differentiable outputs to check gradients for.",
            show_default="check all",
        ),
    ] = None,
    endpoints: Annotated[
        list[str] | None,
        typer.Option(
            "--endpoints",
            help="Endpoints to check gradients for.",
            show_default="check all",
        ),
    ] = None,
    eps: Annotated[
        float,
        typer.Option(
            "--eps",
            help=(
                "Absolute step size for finite differences, applied unscaled to "
                "every differentiated input that is not given its own step via "
                "--eps-for."
            ),
            show_default=True,
        ),
    ] = 1e-4,
    eps_for: Annotated[
        list[str] | None,
        typer.Option(
            "--eps-for",
            help=(
                "Per-input step size as PATH=VALUE, e.g. --eps-for a=1e-3. "
                "Overrides --eps for that input path; repeat for multiple paths. "
                "Use this for inputs whose magnitudes differ by orders of magnitude."
            ),
            metavar="PATH=VALUE",
            show_default=False,
        ),
    ] = None,
    rtol: Annotated[
        float,
        typer.Option(
            "--rtol",
            help="Relative tolerance when comparing finite differences to gradients.",
            show_default=True,
        ),
    ] = 0.1,
    max_evals: Annotated[
        int,
        typer.Option(
            "--max-evals",
            help="Number of input elements to sample, split across differentiable inputs in proportion to their size.",
            show_default=True,
        ),
    ] = 1000,
    max_output_samples: Annotated[
        int | None,
        typer.Option(
            "--max-output-samples",
            help=(
                "Maximum number of output elements sampled when checking "
                "vector_jacobian_product."
            ),
            show_default="check all",
        ),
    ] = None,
    max_failures: Annotated[
        int,
        typer.Option(
            "--max-failures",
            help="Maximum number of failures to report per endpoint.",
            show_default=True,
        ),
    ] = 10,
    seed: Annotated[
        int | None,
        typer.Option(
            "--seed",
            help="Seed for random number generator. If not set, a random seed is used.",
            show_default=False,
        ),
    ] = None,
    show_progress: Annotated[
        bool,
        typer.Option(
            "--show-progress/--no-show-progress",
            help="Show progress bar.",
        ),
    ] = True,
) -> None:
    """Check gradients of endpoints against a finite difference approximation.

    \b
    This is an automated way to check the correctness of the gradients of the different gradient endpoints
    (jacobian, jacobian_vector_product, vector_jacobian_product) of a ``tesseract_api.py`` module.
    It will sample random indices and compare the gradients computed by the gradient endpoints with the
    finite difference approximation.

    \b
    Warning:
        Finite differences are not exact and the comparison is done with a tolerance. This means
        that the check may fail even if the gradients are correct, and vice versa.

    \b
    Finite difference approximations are sensitive to numerical precision. When finite differences
    are reported incorrectly as 0.0, it is likely that the chosen `eps` is too small, especially for
    inputs that do not use float64 precision.

    \b
    Differentiable fields that hold no array are skipped, such as an optional input that was left
    out, or a string passed to an ``Array | str`` field.
    """  # noqa: D301
    config = get_config()
    api_module = get_tesseract_api()
    inputs = _parse_payload(payload)

    spec = CheckGradientsSpec(
        payload=inputs,
        input_paths=input_paths,
        output_paths=output_paths,
        endpoints=endpoints,
        eps=eps,
        eps_for=_parse_eps_for(eps_for) if eps_for else None,
        rtol=rtol,
        max_evals=max_evals,
        max_output_samples=max_output_samples,
        max_failures=max_failures,
        seed=seed,
    )
    result = run_gradient_check(
        api_module,
        spec,
        base_dir=Path(config.input_path) if config.input_path else None,
        show_progress=show_progress,
    )

    typer.echo(result.message)
    if result.status == "failed":
        sys.exit(1)


def _exit_when_parent_closes(fd: int) -> None:
    """Shut down orphaned Tesseract once the far end of `fd` is closed.

    Parent processes are not guaranteed to clean up if ended prematurely.
    However, reading a pipe the parent is meant to hold open is guaranteed to
    return EOF if the parent is no longer live.
    """
    # uvicorn's workers reopen stdin when they start. On Windows they would then
    # block for as long as our thread below is reading the pipe, so we read from
    # a duplicate of it, and replace stdin itself with an empty file (os.devnull).
    watched = os.dup(fd)
    null = os.open(os.devnull, os.O_RDONLY)
    os.dup2(null, fd)
    os.close(null)

    def watch() -> None:
        try:
            while os.read(watched, 1):
                # Nothing is expected to be written; a stray byte is not EOF.
                pass
        except OSError:
            pass
        # Nobody is left to wait for a graceful shutdown, so we kill uvicorn's
        # workers (our multiprocessing children) before exiting. Uvicorn's own
        # shutdown is no option on Windows, where it stops workers with a
        # CTRL_BREAK_EVENT that does not reliably reach them.
        for child in multiprocessing.active_children():
            child.kill()
        os._exit(1)

    threading.Thread(target=watch, daemon=True, name="parent-watch").start()


@app.command("serve")
def serve(
    host: Annotated[str, typer.Option(help="Host IP address")] = "127.0.0.1",
    port: Annotated[int, typer.Option(help="Port number")] = 8000,
    num_workers: Annotated[int, typer.Option(help="Number of worker processes")] = 1,
    parent_pipe_fd: Annotated[
        int | None,
        typer.Option(
            # Plumbing between a parent and the child it spawned, not something a
            # user sets: hidden from --help, and kept out of the environment so
            # it doesn't propagate further.
            hidden=True,
            allow_from_autoenv=False,
            help="Read end of a pipe the spawning process holds open.",
        ),
    ] = None,
) -> None:
    """Start running this Tesseract's web server."""
    if parent_pipe_fd is not None:
        _exit_when_parent_closes(parent_pipe_fd)

    config = get_config()
    # An unusable GPU transport is reported by serve() itself, which also covers
    # servers started without the CLI.
    if config.debug:
        # The server is long-running, so a debugger can attach at any time.
        _start_debug_server(
            wait_for_client=False,
            host=config.debugpy_host,
            port=config.debugpy_port,
        )
    serve_(host=host, port=port, num_workers=num_workers)


def _open_browser_when_healthy(base_url: str, timeout: float) -> None:
    """Open the docs page of the server at `base_url` once it answers /health."""

    def wait_and_open() -> None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            try:
                if requests.get(f"{base_url}/health", timeout=1).ok:
                    webbrowser.open(f"{base_url}/docs")
                    return
            except requests.RequestException:
                pass
            time.sleep(0.1)

    threading.Thread(target=wait_and_open, daemon=True, name="open-browser").start()


@app.command("apidoc")
def apidoc(
    host: Annotated[str, typer.Option(help="Host IP address")] = "127.0.0.1",
    port: Annotated[int, typer.Option(help="Port number")] = 8000,
    browser: Annotated[
        bool,
        typer.Option(help="Open the browser after serving the OpenAPI schema"),
    ] = True,
) -> None:
    """Serve the OpenAPI docs for this Tesseract and open them in a browser."""
    config = get_config()
    # A server bound to all interfaces is reached on this host through
    # loopback; 0.0.0.0 itself is not a connectable address on Windows.
    local_host = "127.0.0.1" if host == "0.0.0.0" else host
    base_url = f"http://{local_host}:{port}"
    print(
        f"Serving OpenAPI docs for Tesseract {config.name} ({config.api_path}) "
        f"at {base_url}/docs",
        file=sys.stderr,
        flush=True,
    )
    print("  Press Ctrl+C to stop", file=sys.stderr, flush=True)
    if browser:
        _open_browser_when_healthy(base_url, timeout=60)
    serve(host=host, port=port)


def _create_user_defined_cli_command(
    app: typer.Typer, user_function: Callable, out_stream: io.TextIOBase | None
) -> None:
    """Creates a click command which sends requests to Tesseract endpoints.

    We need to do this dynamically, as we want to generate docs and usage
    from the Tesseract api's signature and docstrings.

    Args:
        app: The Typer application to add the command to.
        user_function: The user-defined function to create a CLI command for.
        out_stream: The default output stream to write to. If None, defaults to
            sys.stdout at the time of invocation.
    """
    InputSchema = user_function.__annotations__.get("payload", None)
    OutputSchema = user_function.__annotations__.get("return", None)

    def _callback_wrapper(**kwargs: Any):
        validate_gpu_transport_config()
        config = get_config()
        input_path = config.input_path
        output_path = config.output_path
        output_format = config.output_format
        output_file = config.output_file

        out_stream_ = out_stream or sys.stdout

        user_function_args = {}

        if InputSchema is not None:
            payload = kwargs["payload"]
            try:
                user_function_args["payload"] = InputSchema.model_validate(
                    payload,
                    context={"base_dir": input_path},
                )
            except ValidationError as e:
                # The command was used correctly; the data it was given is invalid.
                # Report that as plain lines, not as a usage error.
                typer.echo(_format_validation_error(e, InputSchema), err=True)
                raise typer.Exit(code=2) from e

        if output_path:
            Path(output_path).mkdir(parents=True, exist_ok=True)

        # Use stderr sink so logs are streamed when running in container
        stderr_sink = lambda msg: print(msg, file=sys.stderr, flush=True)

        profiler = Profiler(enabled=config.profiling)

        with start_run(base_dir=output_path, log_sink=stderr_sink):
            with profiler:
                result = user_function(**user_function_args)

            # Print profiling stats inside start_run context
            # so they go through stdio redirection to the log file
            profiler.print_stats()

        result = output_to_bytes(
            result,
            output_format,
            output_path,
            compression=config.compression,
        )

        # write raw bytes to out_stream.buffer to support binary data (which may e.g. be piped)
        if not output_file:
            out_stream_.buffer.write(result)
            out_stream_.flush()
        else:
            write_to_path(result, f"{output_path}/{output_file}")

    function_name = user_function.__name__.replace("_", "-")

    # Assemble docstring
    function_doc = [_prettify_docstring(user_function.__doc__)]

    if InputSchema is not None and hasattr(InputSchema, "model_fields"):
        function_doc.append(
            "\nFirst argument is the payload, which should be a JSON object with the following structure."
        )

        # \b\n disables click's automatic formatting
        function_doc.append("\n\nInput schema:")
        function_doc.append(_schema_to_docstring(InputSchema, current_indent=4))

    if OutputSchema is not None and hasattr(OutputSchema, "model_fields"):
        function_doc.append("\n\nReturns:")
        function_doc.append(_schema_to_docstring(OutputSchema, current_indent=4))

    if InputSchema is not None:

        def command_func(payload: str):
            parsed_payload = _parse_payload(payload)
            return _callback_wrapper(payload=parsed_payload)

    else:

        def command_func():
            return _callback_wrapper()

    help_string = "\n".join(function_doc).replace("\n\n", "\n\n\b")
    decorator = app.command(
        function_name,
        short_help=f"Call the Tesseract function {function_name}.",
        help=help_string,
    )
    decorator(command_func)


def _add_user_commands_to_cli(app: typer.Typer, out_stream: io.IOBase | None) -> None:
    tesseract_package = get_tesseract_api()
    endpoints = create_endpoints(tesseract_package)

    def openapi_schema() -> dict:
        """Get the openapi.json schema."""
        openapi_schema_ = create_rest_api(tesseract_package).openapi()
        return openapi_schema_

    endpoints.append(openapi_schema)

    for func in endpoints:
        # Has a hand-written command with friendlier options (see check_gradients above)
        if func.__name__ == "check_gradients":
            continue
        _create_user_defined_cli_command(app, func, out_stream)


def _configure_required_file_load() -> None:
    """Sets attributes needed for tesseract_core.runtime.experimental:require_file() when tesseract_api.py is loaded."""
    skip_required_file_load_args = [
        "-h",
        "--help",
        "--version",
        "-v",
        "openapi-schema",
    ]
    # Make sure input_path is available when loading tesseract_api.py for the first time
    # (needed to resolve required files)
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--input-path", type=Path)

    def fail(message: str) -> NoReturn:
        raise ValueError("No input path provided after --input-path argument.")

    parser.error = fail
    input_path = parser.parse_known_args(sys.argv[1:])[0].input_path
    if input_path is not None:
        update_config(input_path=input_path.as_posix())
    if (
        any(arg in sys.argv for arg in skip_required_file_load_args)
        or os.environ.get("_TESSERACT_IS_BUILDING", "0") == "1"
    ):
        # Skip loading if unnecessary (based on above arguments) or during build time
        tesseract_core.runtime.experimental.SKIP_REQUIRED_FILE_CHECK = True


def _apply_global_options() -> None:
    """Apply the global config options in argv before any command is registered.

    Typer only parses them when the app runs, which is after the Tesseract API
    has been imported and the debugger would have to be attached. Options after
    the command are seen too, as the group takes its options from anywhere.
    """
    command = typer.main.get_command(app)
    try:
        ctx = command.make_context(
            "tesseract-runtime",
            sys.argv[1:],
            resilient_parsing=True,
            auto_envvar_prefix="TESSERACT_RUNTIME",
        )
    except Exception:  # noqa: BLE001 - reported by the later parse
        # Malformed options raise Click's exceptions, which Typer vendors under
        # a private module, so they can't be caught by name.
        return
    try:
        main_callback(**ctx.params)
    except UsageError:
        # Reported by the later parse, like malformed options
        return


def main() -> None:
    """Entrypoint for the command line interface."""
    use_utf8_stdio()
    # Redirect stdout to stderr to avoid mixing any output with the JSON response.
    with redirect_fd(sys.stdout, sys.stderr) as orig_stdout:
        # Fail as fast as possible if the Tesseract API path is not set
        api_path = get_config().api_path
        if not api_path.is_file():
            print(
                f"Tesseract API file '{api_path}' does not exist. "
                "Please ensure it is a valid file, or set the TESSERACT_API_PATH "
                "environment variable to the path of your Tesseract API file.\n"
                "\n"
                "Example:\n"
                "    $ export TESSERACT_API_PATH=/path/to/your/tesseract_api.py\n"
                "\n"
                "Aborted.",
                file=sys.stderr,
            )
            sys.exit(1)

        _configure_required_file_load()
        _apply_global_options()

        # Attach the debugger before the Tesseract API is imported below (during
        # command registration) so module-level code can be debugged too. The
        # command isn't parsed yet, so we inspect argv directly (like
        # `_configure_required_file_load` above): `serve` and `apidoc` launch their own
        # non-blocking debugger and must not block, and help should not block.
        skip_debug_wait_args = {"serve", "apidoc", "-h", "--help"}
        config = get_config()
        if config.debug and not skip_debug_wait_args.intersection(sys.argv):
            _start_debug_server(
                wait_for_client=True,
                host=config.debugpy_host,
                port=config.debugpy_port,
            )

        _add_user_commands_to_cli(app, out_stream=orig_stdout)
        app(auto_envvar_prefix="TESSERACT_RUNTIME")


if __name__ == "__main__":
    main()
