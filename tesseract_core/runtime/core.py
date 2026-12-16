# Copyright 2025 Pasteur Labs. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

import importlib.util
import json
import os
import sys
from collections.abc import Callable, Generator
from contextlib import contextmanager
from io import TextIOBase
from pathlib import Path
from types import ModuleType
from typing import Any, TextIO

import numpy as np
from pydantic import BaseModel

from .config import get_config
from .logs import get_logger, is_tracing_enabled
from .schema_generation import (
    create_abstract_eval_schema,
    create_apply_schema,
    create_gradient_schema,
)


def _trace(msg: str, obj: BaseModel) -> None:
    """Log a trace message with formatted BaseModel, only if tracing is enabled."""
    if not is_tracing_enabled():
        return

    def format_array(arr: np.ndarray, max_elements: int = 10) -> str:
        data_repr = repr(arr.flatten()[:max_elements].tolist())
        if arr.size > max_elements:
            data_repr = data_repr[:-1] + ", ...]"
        return f"Array(shape={arr.shape}, dtype={arr.dtype}, data={data_repr})"

    def format_value(v: Any) -> Any:
        if isinstance(v, np.ndarray):
            return format_array(v)
        elif isinstance(v, dict):
            return {k: format_value(val) for k, val in v.items()}
        elif isinstance(v, list):
            return [format_value(item) for item in v]
        return v

    formatted_dict = {k: format_value(v) for k, v in obj.model_dump().items()}

    try:
        formatted = json.dumps(formatted_dict, indent=2, default=str)
    except (TypeError, ValueError):
        formatted = repr(formatted_dict)

    get_logger().debug("%s\n%s", msg, formatted)


def use_utf8_stdio() -> None:
    """Write stdout and stderr as UTF-8, which is how callers read them back."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")


@contextmanager
def redirect_fd(from_: TextIO, to_: TextIO | int) -> Generator[TextIO, None, None]:
    """Redirect a file descriptor at OS level.

    Args:
        from_: The file object to redirect from.
        to_: The file descriptor or file object to redirect to.

    Yields:
        A writable file object connected to the original file descriptor.
    """
    orig_fd = os.dup(from_.fileno())
    from_.flush()
    if isinstance(to_, TextIOBase):
        to_ = to_.fileno()
    assert isinstance(to_, int)
    os.dup2(to_, from_.fileno())
    orig_fd_file = os.fdopen(orig_fd, "w", closefd=True)
    try:
        yield orig_fd_file
    finally:
        from_.flush()
        os.dup2(orig_fd, from_.fileno())
        orig_fd_file.close()


def load_module_from_path(path: Path | str) -> ModuleType:
    """Load a module from a file path.

    Temporarily puts the module's parent folder on PYTHONPATH to ensure local imports work as expected.
    """
    path = Path(path)

    if not path.is_file():
        raise ImportError(f"Could not load module from {path} (is not a file)")

    module_name = path.stem
    module_dir = path.parent.resolve()

    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None:
        raise ImportError(f"Could not load module from {path}")

    module = importlib.util.module_from_spec(spec)
    prev_pythonpath = os.environ.get("PYTHONPATH")

    try:
        sys.path.append(str(module_dir))

        # Let subprocesses import from module_dir, without leaking the rest of sys.path
        pythonpath = [str(module_dir)]
        if prev_pythonpath:
            pythonpath.append(prev_pythonpath)
        os.environ["PYTHONPATH"] = os.pathsep.join(pythonpath)

        # Register in sys.modules so functions can be pickled for multiprocessing.
        # This allows pickle to find the module via func.__module__.
        # Note: This may shadow a user package with the same name, but that's
        # acceptable since tesseract_api.py is the entry point for the runtime.
        sys.modules[module_name] = module

        spec.loader.exec_module(module)
    except Exception as exc:
        # Restore sys.path and PYTHONPATH on failure
        if str(module_dir) in sys.path:
            sys.path.remove(str(module_dir))
        if prev_pythonpath is None:
            os.environ.pop("PYTHONPATH", None)
        else:
            os.environ["PYTHONPATH"] = prev_pythonpath
        sys.modules.pop(module_name, None)
        raise ImportError(f"Could not load module from {path}") from exc
    return module


def get_supported_endpoints(api_module: ModuleType) -> tuple[str, ...]:
    """Get available Tesseract functions.

    Returns:
        All optional function names defined by the Tesseract.
    """
    optional_funcs = {
        "jacobian",
        "jacobian_vector_product",
        "vector_jacobian_product",
        "abstract_eval",
    }
    return tuple(func for func in optional_funcs if hasattr(api_module, func))


def get_tesseract_api() -> ModuleType:
    """Import tesseract_api.py file."""
    return load_module_from_path(get_config().api_path)


def get_input_schema(endpoint_function: Callable) -> type[BaseModel]:
    """Get the input schema of an endpoint function."""
    schema = endpoint_function.__annotations__["payload"]
    if not issubclass(schema, BaseModel):
        raise TypeError(f"Expected BaseModel, got {schema}")
    return schema


def get_output_schema(endpoint_function: Callable) -> type[BaseModel]:
    """Get the output schema of an endpoint function."""
    schema = endpoint_function.__annotations__["return"]
    if not issubclass(schema, BaseModel):
        raise TypeError(f"Expected BaseModel, got {schema}")
    return schema


def check_tesseract_api(api_module: ModuleType) -> None:
    """Performs basic checks on the Tesseract API module."""
    required_schemas = ("InputSchema", "OutputSchema")
    required_endpoints = ("apply",)

    for schema_name in required_schemas:
        try:
            schema = getattr(api_module, schema_name)
            if not issubclass(schema, BaseModel):
                raise TypeError(
                    f"{schema_name} is not a subclass of pydantic.BaseModel",
                )
        except AttributeError as err:
            raise TypeError(
                f"{schema_name} is not defined in Tesseract API module {api_module.__name__}",
            ) from err

    for endpoint_name in required_endpoints:
        try:
            _ = getattr(api_module, endpoint_name)
        except AttributeError as err:
            raise TypeError(
                f"{endpoint_name} is not defined in Tesseract API module {api_module.__name__}",
            ) from err


def _make_validate_endpoint(name: str, Payload: type[BaseModel]) -> Callable:
    """Create an endpoint that validates a payload for endpoint `name` without running it."""

    def validate(payload: Payload) -> None:
        # Validation happens where the payload is parsed, exactly as for `name`
        pass

    validate.__name__ = validate.__qualname__ = f"validate_{name}"
    validate.__doc__ = (
        f"Check a payload for {name} without running it.\n\n"
        f"Validates the payload exactly as {name} does and reports the same errors. "
        "Returns nothing if the payload is valid."
    )
    return validate


def create_endpoints(api_module: ModuleType) -> list[Callable]:
    """Create the Tesseract API endpoints.

    This ensures proper type annotations, signatures, and validation for the external-facing API.

    Args:
        api_module: The Tesseract API module.

    Returns:
        A tuple of all Tesseract API endpoints as callables.
    """
    supported_functions = get_supported_endpoints(api_module)

    endpoints = []

    def assemble_docstring(wrapped_func: Callable):
        """Decorator to assemble a docstring from multiple functions."""

        def inner(otherfunc: Callable):
            doc_parts = []
            if otherfunc.__doc__:
                doc_parts.append(otherfunc.__doc__)

            if wrapped_func.__doc__:
                doc_parts.append(wrapped_func.__doc__)

            otherfunc.__doc__ = "\n\n".join(doc_parts)
            return otherfunc

        return inner

    ApplyInputSchema, ApplyOutputSchema = create_apply_schema(
        api_module.InputSchema, api_module.OutputSchema
    )

    @assemble_docstring(api_module.apply)
    def apply(payload: ApplyInputSchema) -> ApplyOutputSchema:
        """Apply the Tesseract to the input data."""
        _trace("apply() called with inputs:", payload.inputs)
        out = api_module.apply(payload.inputs)
        # NOTE: If the output schema has custom validators, they are effectively triggered
        # twice (once in the user code, once in the endpoint wrapper). This is not ideal but
        # should be the lesser evil to ensure validation of the final output.
        if isinstance(out, api_module.OutputSchema):
            # round_trip leaves out computed fields, which are not inputs to validate
            out = out.model_dump(round_trip=True)
        result = ApplyOutputSchema.model_validate(out)
        _trace("apply() returned:", result)
        return result

    endpoints.append(apply)

    if "jacobian" in supported_functions:
        JacobianInputSchema, JacobianOutputSchema = create_gradient_schema(
            api_module.InputSchema, api_module.OutputSchema, gradient_type="jacobian"
        )

        @assemble_docstring(api_module.jacobian)
        def jacobian(payload: JacobianInputSchema) -> JacobianOutputSchema:
            """Computes the Jacobian of the Tesseract.

            Differentiates ``jac_outputs`` with respect to ``jac_inputs``, at the point ``inputs``.
            """
            _trace("jacobian() called with payload:", payload)
            out = api_module.jacobian(**dict(payload))
            result = JacobianOutputSchema.model_validate(
                out,
                context={
                    "output_keys": payload.jac_outputs,
                    "input_keys": payload.jac_inputs,
                },
            )
            _trace("jacobian() returned:", result)
            return result

        endpoints.append(jacobian)

    if "jacobian_vector_product" in supported_functions:
        JVPInputSchema, JVPOutputSchema = create_gradient_schema(
            api_module.InputSchema, api_module.OutputSchema, gradient_type="jvp"
        )

        @assemble_docstring(api_module.jacobian_vector_product)
        def jacobian_vector_product(payload: JVPInputSchema) -> JVPOutputSchema:
            """Compute the Jacobian vector product of the Tesseract at the input data.

            Evaluates the Jacobian vector product between the Jacobian given by ``jvp_outputs``
            with respect to ``jvp_inputs`` at the point ``inputs`` and the given tangent vector.
            """
            _trace("jacobian_vector_product() called with payload:", payload)
            out = api_module.jacobian_vector_product(**dict(payload))
            result = JVPOutputSchema.model_validate(
                out, context={"output_keys": payload.jvp_outputs}
            )
            _trace("jacobian_vector_product() returned:", result)
            return result

        endpoints.append(jacobian_vector_product)

    if "vector_jacobian_product" in supported_functions:
        VJPInputSchema, VJPOutputSchema = create_gradient_schema(
            api_module.InputSchema, api_module.OutputSchema, gradient_type="vjp"
        )

        @assemble_docstring(api_module.vector_jacobian_product)
        def vector_jacobian_product(payload: VJPInputSchema) -> VJPOutputSchema:
            """Compute the Jacobian vector product of the Tesseract at the input data.

            Computes the vector Jacobian product between the Jacobian given by ``vjp_outputs``
            with respect to ``vjp_inputs`` at the point ``inputs`` and the given cotangent vector.
            """
            _trace("vector_jacobian_product() called with payload:", payload)
            out = api_module.vector_jacobian_product(**dict(payload))
            result = VJPOutputSchema.model_validate(
                out, context={"input_keys": payload.vjp_inputs}
            )
            _trace("vector_jacobian_product() returned:", result)
            return result

        endpoints.append(vector_jacobian_product)

    def health() -> dict[str, Any]:
        """Get health status of the Tesseract instance."""
        return {"status": "ok"}

    endpoints.append(health)

    if "abstract_eval" in supported_functions:
        AbstractEvalInputSchema, AbstractEvalOutputSchema = create_abstract_eval_schema(
            api_module.InputSchema, api_module.OutputSchema
        )

        @assemble_docstring(api_module.abstract_eval)
        def abstract_eval(payload: AbstractEvalInputSchema) -> AbstractEvalOutputSchema:
            """Perform abstract evaluation of the Tesseract on the input data."""
            _trace("abstract_eval() called with inputs:", payload.inputs)
            out = api_module.abstract_eval(payload.inputs)
            result = AbstractEvalOutputSchema.model_validate(out)
            _trace("abstract_eval() returned:", result)
            return result

        endpoints.append(abstract_eval)

    # Each endpoint that takes a payload gets a validate_<endpoint> twin, added
    # before the testing endpoints so those don't get one.
    for endpoint in list(endpoints):
        Payload = endpoint.__annotations__.get("payload")
        if Payload is not None:
            endpoints.append(_make_validate_endpoint(endpoint.__name__, Payload))

    gradient_endpoints = {
        "jacobian",
        "jacobian_vector_product",
        "vector_jacobian_product",
    }
    if gradient_endpoints.intersection(supported_functions):
        from tesseract_core.runtime.testing.finite_differences import (
            make_check_gradients_endpoint,
        )

        endpoints.append(make_check_gradients_endpoint(api_module))

    from tesseract_core.runtime.testing.regression import make_test_endpoint

    test = make_test_endpoint(api_module, endpoints)
    endpoints.append(test)

    return endpoints
