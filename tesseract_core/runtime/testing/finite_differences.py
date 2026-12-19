# Copyright 2025 Pasteur Labs. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

import secrets
import traceback
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from functools import wraps
from pathlib import Path
from types import ModuleType
from typing import (
    Any,
    Literal,
    NamedTuple,
    get_args,
)

import numpy as np
from numpy.typing import ArrayLike
from pydantic import BaseModel
from rich.progress import Progress

from ..config import get_config
from ..core import create_endpoints, get_input_schema, get_output_schema
from ..tree_transforms import (
    escape_dict_key,
    get_at_path,
    is_arraylike,
    set_at_path,
    split_path,
)

GradientEndpointName = Literal[
    "jacobian", "jacobian_vector_product", "vector_jacobian_product"
]


class GradientCheckResult(NamedTuple):
    """Result of a gradient check (Jacobian row).

    Attributes:
        in_path: The input path of the gradient check.
        out_path: The output path of the gradient check.
        idx: The row index of the gradient check.
        grad_val: The value of the gradient at the given index.
        ref_val: The value of the reference gradient at the given index.
        exception: The exception raised during the gradient check, if any.
    """

    in_path: str
    out_path: str
    idx: tuple[int, ...]
    grad_val: ArrayLike | None
    ref_val: ArrayLike | None
    exception: str | None


def _dump_outputs(outputs: BaseModel | Mapping) -> Mapping:
    """Outputs of apply as a dict, since apply may return one directly."""
    return outputs if isinstance(outputs, Mapping) else outputs.model_dump()


def _is_sequence(value: Any) -> bool:
    """Check whether a value can be walked by a `[]` path part."""
    return isinstance(value, Sequence) and not isinstance(value, (str, bytes))


def expand_path_pattern(path_pattern: str, inputs: dict[str, Any]) -> list[str]:
    """Expand a path pattern to a list of all matching paths in the given pytree.

    For example, given the path pattern `a.[].{}`, and the inputs `{"a": [{"b": 1}, {"c": 2}]}`,
    this function would return `["a.[0].{b}", "a.[1].{c}"]`.

    Patterns come from the schema, so a union type (`Array | None`, `Array | str`,
    `list | str`, `dict | str`) can hold something other than an array or container at
    any point along a path. Such a path has no gradient to check, so it is skipped
    rather than aborting the whole expansion.
    """
    parts = split_path(path_pattern)

    def _handle_part(
        parts: Sequence[str], current_inputs: Any, current_path: list[str]
    ) -> list[str]:
        """Recursively expand each part separately."""
        if not parts:
            if not is_arraylike(current_inputs):
                return []
            return [".".join(current_path)]

        paths = []
        part = parts[0]

        if part == "[]":
            # sequence access
            if not _is_sequence(current_inputs):
                return []
            for i, _ in enumerate(current_inputs):
                subpaths = _handle_part(
                    parts[1:], current_inputs[i], [*current_path, f"[{i}]"]
                )
                paths.extend(subpaths)
        elif part == "{}":
            # dictionary access
            if not isinstance(current_inputs, Mapping):
                return []
            for key in current_inputs:
                subpaths = _handle_part(
                    parts[1:],
                    current_inputs[key],
                    [*current_path, f"{{{escape_dict_key(str(key))}}}"],
                )
                paths.extend(subpaths)
        else:
            if not isinstance(current_inputs, Mapping):
                return []
            subpaths = _handle_part(
                parts[1:], current_inputs[part], [*current_path, part]
            )
            paths.extend(subpaths)
        return paths

    return _handle_part(parts, inputs, [])


def get_differentiable_paths(
    apply_endpoint_fn: Callable, inputs: dict[str, Any], outputs: dict[str, Any]
) -> tuple[list[str], list[str]]:
    """Get the paths of all differentiable leaves present in the given inputs and outputs."""
    InputSchema = get_input_schema(apply_endpoint_fn)
    OutputSchema = get_output_schema(apply_endpoint_fn)

    diffable_input_paths = InputSchema.differentiable_arrays
    diffable_output_paths = OutputSchema.differentiable_arrays

    ad_inputs = []
    for pattern in diffable_input_paths:
        ad_inputs.extend(expand_path_pattern(pattern, inputs))

    ad_outputs = []
    for pattern in diffable_output_paths:
        ad_outputs.extend(expand_path_pattern(pattern, outputs))

    return ad_inputs, ad_outputs


def _by_index(input_path: Any, output_path: Any, input_idx: Any) -> tuple:
    """Key a per-index Jacobian row on the triple it depends on."""
    return (input_path, output_path, tuple(input_idx))


class _VjpSweepTarget(NamedTuple):
    """Target specification for a shared VJP sweep.

    When ``sampled_outputs`` is None, all output elements are evaluated
    exhaustively. When it is a tuple of coordinates, only those coordinates are
    evaluated.
    """

    wanted_inputs: tuple[tuple[int, ...], ...]
    sampled_outputs: tuple[tuple[int, ...], ...] | None = None


def _by_sampled_set(
    input_path: Any,
    output_path: Any,
    target: _VjpSweepTarget,
) -> tuple:
    """Key a VJP sweep on the path pair and the sampled input/output set it answers for."""
    return (
        input_path,
        output_path,
        tuple(target.wanted_inputs),
        target.sampled_outputs,
    )


def _cached_function(*, key_fn: Callable) -> Callable:
    """Memoise on a key derived from the call's path arguments.

    ``key_fn`` receives ``(input_path, output_path, fifth_positional)`` and
    returns the cache key, so the caller decides the granularity.
    """

    def _decorate(fn: Callable) -> Callable:
        cache = {}

        @wraps(fn)
        def _wrapper(*args: Any, **kwargs: Any) -> Any:
            _, _, input_path, output_path, fifth, *_ = args
            key = key_fn(input_path, output_path, fifth)
            if key not in cache:
                try:
                    cache[key] = fn(*args, **kwargs)
                except Exception as e:  # noqa: BLE001 - cached and re-raised below
                    cache[key] = e
            if isinstance(cache[key], Exception):
                raise cache[key]
            return cache[key]

        _wrapper.clear_cache = cache.clear
        return _wrapper

    return _decorate


def _perturb_input(
    inputs_dict: dict[str, Any],
    input_path: str,
    idx: tuple[int, ...],
    eps: float,
) -> dict[str, Any]:
    """Perturb a single element of an input array by eps.

    Args:
        inputs_dict: The input dictionary to perturb.
        input_path: Path to the input array to perturb.
        idx: Index within the array to perturb (empty tuple for scalars).
        eps: Perturbation magnitude (can be negative).

    Returns:
        A new dictionary with the perturbed input.
    """
    input_val = np.asarray(get_at_path(inputs_dict, input_path)).copy()
    # In place, so the step is rounded to the input's dtype, also for scalars
    input_val[idx] += eps
    return set_at_path(inputs_dict, {input_path: input_val})


def _element(
    inputs_dict: dict[str, Any], input_path: str, idx: tuple[int, ...]
) -> np.number:
    """The element of an input at idx (empty tuple for scalars)."""
    return np.asarray(get_at_path(inputs_dict, input_path))[idx]


def _step_too_small(eps: float, what: str, spacing: float | None = None) -> ValueError:
    """Error for a step that rounding to the input's dtype cancelled."""
    hint = (
        f"Values of its dtype are {spacing:.3g} apart there, so use an eps well "
        "above that."
        if spacing is not None
        else "Use a larger eps."
    )
    return ValueError(
        f"A step of eps={eps} does not change {what}, because it is below the "
        f"precision of the input's dtype at that value. {hint}"
    )


def _check_step(
    step: np.number,
    inputs_dict: dict[str, Any],
    input_path: str,
    idx: tuple[int, ...],
    eps: float,
) -> None:
    """Raise if rounding to the input's dtype cancelled the step."""
    if step == 0:
        value = _element(inputs_dict, input_path, idx)
        raise _step_too_small(
            eps,
            f"input '{input_path}' at index {idx}",
            float(np.abs(np.spacing(value))),
        )


def _compute_central_diff_rows(
    apply_fn: Callable,
    inputs_dict: dict[str, Any],
    input_schema: type[BaseModel],
    input_path: str,
    output_paths: Iterable[str],
    idx: tuple[int, ...],
    eps: float,
) -> dict[str, ArrayLike]:
    """Compute a Jacobian row per output using central finite differences.

    This is the core computation shared between gradient checking and the
    finite_difference_jacobian helper. All outputs come from the same two
    evaluations of apply_fn.

    Args:
        apply_fn: Function that takes validated inputs and returns outputs.
        inputs_dict: Dictionary of input values.
        input_schema: Pydantic schema for validating inputs.
        input_path: Path to the input being differentiated.
        output_paths: Paths to the outputs to differentiate.
        idx: Index within the input array (empty tuple for scalars).
        eps: Perturbation magnitude.

    Returns:
        The gradient of each output path with respect to input_path[idx].
    """
    output_paths = list(output_paths)
    if not output_paths:
        return {}
    inputs_plus = _perturb_input(inputs_dict, input_path, idx, eps)
    inputs_minus = _perturb_input(inputs_dict, input_path, idx, -eps)
    step = (
        _element(inputs_plus, input_path, idx) - _element(inputs_minus, input_path, idx)
    ).real
    _check_step(step, inputs_dict, input_path, idx, eps)

    outputs_plus = _dump_outputs(apply_fn(input_schema.model_validate(inputs_plus)))
    outputs_minus = _dump_outputs(apply_fn(input_schema.model_validate(inputs_minus)))

    return {
        output_path: (
            get_at_path(outputs_plus, output_path)
            - get_at_path(outputs_minus, output_path)
        )
        / step
        for output_path in output_paths
    }


def _compute_forward_diff_rows(
    apply_fn: Callable,
    inputs_dict: dict[str, Any],
    base_outputs: dict[str, Any],
    input_schema: type[BaseModel],
    input_path: str,
    output_paths: Iterable[str],
    idx: tuple[int, ...],
    eps: float,
) -> dict[str, ArrayLike]:
    """Compute a Jacobian row per output using forward finite differences.

    All outputs come from the same evaluation of apply_fn.

    Args:
        apply_fn: Function that takes validated inputs and returns outputs.
        inputs_dict: Dictionary of input values.
        base_outputs: Pre-computed outputs at the base point.
        input_schema: Pydantic schema for validating inputs.
        input_path: Path to the input being differentiated.
        output_paths: Paths to the outputs to differentiate.
        idx: Index within the input array (empty tuple for scalars).
        eps: Perturbation magnitude.

    Returns:
        The gradient of each output path with respect to input_path[idx].
    """
    output_paths = list(output_paths)
    if not output_paths:
        return {}
    inputs_plus = _perturb_input(inputs_dict, input_path, idx, eps)
    step = (
        _element(inputs_plus, input_path, idx) - _element(inputs_dict, input_path, idx)
    ).real
    _check_step(step, inputs_dict, input_path, idx, eps)
    outputs_plus = _dump_outputs(apply_fn(input_schema.model_validate(inputs_plus)))

    return {
        output_path: (
            get_at_path(outputs_plus, output_path)
            - get_at_path(base_outputs, output_path)
        )
        / step
        for output_path in output_paths
    }


@_cached_function(key_fn=_by_index)
def _jacobian_via_apply(
    endpoints_func: dict[str, Callable],
    inputs: dict[str, Any],
    input_path: str,
    output_path: str,
    input_idx: tuple[int, ...],
    eps: float = 1e-4,
) -> ArrayLike:
    """Compute a Jacobian row using central finite differences."""
    apply_fn = endpoints_func["apply"]
    ApplySchema = get_input_schema(apply_fn)

    # Wrap the apply function to match expected signature
    def wrapped_apply(validated_inputs: Any) -> Any:
        return apply_fn(validated_inputs)

    # Create a schema that wraps inputs in {"inputs": ...}
    class WrappedSchema(BaseModel):
        inputs: dict

        @classmethod
        def model_validate(cls, obj: Any) -> Any:
            return ApplySchema.model_validate({"inputs": obj})

    return _compute_central_diff_rows(
        wrapped_apply, inputs, WrappedSchema, input_path, [output_path], input_idx, eps
    )[output_path]


@_cached_function(key_fn=_by_index)
def _jacobian_via_jacobian(
    endpoints_func: dict[str, Callable],
    inputs: dict[str, Any],
    input_path: Sequence[str],
    output_path: Sequence[str],
    input_idx: tuple[int, ...],
) -> ArrayLike:
    """Compute a Jacobian row using the jacobian endpoint."""
    jac_fn = endpoints_func["jacobian"]

    def _jacobian(inputs: dict[str, Any]) -> dict[str, Any]:
        JacSchema = get_input_schema(jac_fn)
        return jac_fn(
            JacSchema.model_validate(
                {
                    "inputs": inputs,
                    "jac_inputs": [input_path],
                    "jac_outputs": [output_path],
                }
            )
        ).model_dump()

    output = _jacobian(inputs)
    output_val = output[output_path][input_path]
    # Jacobian output has shape (*output_shape, *input_shape), where we slice into input_shape
    # while passing through output_shape.
    jac_slice = (slice(None),) * (output_val.ndim - len(input_idx)) + tuple(input_idx)
    return output_val[jac_slice]


@_cached_function(key_fn=_by_index)
def _jacobian_via_jvp(
    endpoints_func: dict[str, Callable],
    inputs: dict[str, Any],
    input_path: Sequence[str],
    output_path: Sequence[str],
    input_idx: tuple[int, ...],
) -> ArrayLike:
    """Compute a Jacobian row using the jacobian_vector_product endpoint."""
    jvp_fn = endpoints_func["jacobian_vector_product"]
    JvpSchema = get_input_schema(jvp_fn)

    tangent = np.zeros_like(get_at_path(inputs, input_path))
    tangent[input_idx] = 1
    jvp = jvp_fn(
        JvpSchema.model_validate(
            {
                "inputs": inputs,
                "jvp_inputs": [input_path],
                "jvp_outputs": [output_path],
                "tangent_vector": {input_path: tangent},
            }
        )
    ).model_dump()
    return jvp[output_path]


@_cached_function(key_fn=_by_sampled_set)
def _vjp_sweep(
    endpoints_func: dict[str, Callable],
    inputs: dict[str, Any],
    input_path: Sequence[str],
    output_path: Sequence[str],
    target: _VjpSweepTarget,
    outputs: dict[str, Any],
) -> dict[tuple[int, ...], ArrayLike]:
    """Sweep one-hot cotangents over the output and keep the wanted rows.

    One VJP call with a one-hot cotangent returns the gradient with respect
    to every element of ``input_path``, so a single sweep over the output
    elements answers for all sampled indices at once.

    When ``target.sampled_outputs`` is None, all output elements are swept
    exhaustively. When it is a tuple of coordinates, only those coordinates are
    evaluated.
    """
    vjp_fn = endpoints_func["vector_jacobian_product"]
    VjpSchema = get_input_schema(vjp_fn)
    template = np.zeros_like(get_at_path(outputs, output_path))

    if target.sampled_outputs is None:
        rows = {idx: np.zeros_like(template) for idx in target.wanted_inputs}
        for col_idx in np.ndindex(template.shape):
            cotangent = np.zeros_like(template)
            cotangent[col_idx] = 1
            vjp = vjp_fn(
                VjpSchema.model_validate(
                    {
                        "inputs": inputs,
                        "vjp_inputs": [input_path],
                        "vjp_outputs": [output_path],
                        "cotangent_vector": {output_path: cotangent},
                    }
                )
            ).model_dump()
            grad = vjp[input_path]
            for idx in target.wanted_inputs:
                rows[idx][col_idx] = grad[idx]
        return rows

    rows = {
        idx: np.zeros(len(target.sampled_outputs), dtype=template.dtype)
        for idx in target.wanted_inputs
    }
    for col_pos, col_idx in enumerate(target.sampled_outputs):
        cotangent = np.zeros_like(template)
        cotangent[col_idx] = 1
        vjp = vjp_fn(
            VjpSchema.model_validate(
                {
                    "inputs": inputs,
                    "vjp_inputs": [input_path],
                    "vjp_outputs": [output_path],
                    "cotangent_vector": {output_path: cotangent},
                }
            )
        ).model_dump()
        grad = vjp[input_path]
        for idx in target.wanted_inputs:
            rows[idx][col_pos] = grad[idx]
    return rows


def _jacobian_via_vjp(
    endpoints_func: dict[str, Callable],
    inputs: dict[str, Any],
    input_path: Sequence[str],
    output_path: Sequence[str],
    input_idx: tuple[int, ...],
    outputs: dict[str, Any],
    sampled_input_idx: tuple[tuple[int, ...], ...] = (),
    sampled_output_idx: tuple[tuple[int, ...], ...] | None = None,
) -> ArrayLike:
    """Return one Jacobian row from the sweep shared by this path pair.

    ``sampled_input_idx`` is the set this pair will be asked for. It goes
    into the cache key so that one sweep serves every index in it, which is
    the granularity the sweep actually answers at, while callers keep asking
    for a single row like the other three helpers.
    """
    wanted = tuple(dict.fromkeys((*sampled_input_idx, tuple(input_idx))))
    target = _VjpSweepTarget(wanted_inputs=wanted, sampled_outputs=sampled_output_idx)
    return _vjp_sweep(endpoints_func, inputs, input_path, output_path, target, outputs)[
        tuple(input_idx)
    ]


_jacobian_via_vjp.clear_cache = _vjp_sweep.clear_cache


def _sample_coordinates(
    shape: tuple[int, ...],
    count: int,
    rng: np.random.RandomState,
    *,
    replace: bool = True,
) -> list[tuple[int, ...]]:
    """Sample coordinate tuples from an array of the given shape.

    Args:
        shape: Shape of the array to sample from.
        count: Number of coordinates to sample.
        rng: Random number generator to use.
        replace: Whether to sample with or without replacement.

    Returns:
        List of coordinate tuples within the given shape.
    """
    if not shape:
        return [()] * count
    total_elements = int(np.prod(shape, dtype=int))
    if total_elements == 0:
        return []
    flat_indices = rng.choice(total_elements, size=count, replace=replace)
    unraveled = np.unravel_index(flat_indices, shape)
    coords = zip(*(tuple(int(x) for x in dim) for dim in unraveled), strict=True)
    return list(coords)


def _sample_indices(
    inputs: dict[str, Any],
    diff_inputs: list[str],
    diff_outputs: list[str],
    max_evals: int,
    rng: np.random.RandomState,
) -> list[tuple[str, str, tuple[int, ...]]]:
    """Sample combinations of (input_path, output_path, row_idx) to check.

    row_idx are sampled at random, proportional to the size of the input.
    """
    input_shapes = {path: get_at_path(inputs, path).shape for path in diff_inputs}
    total_elements = sum(np.prod(shape) for shape in input_shapes.values())

    idx_per_input = {}
    for path, shape in input_shapes.items():
        if not shape:
            idx_per_input[path] = [()]
            continue
        n_evals = max(1, int(max_evals * np.prod(shape) / total_elements))
        idx_per_input[path] = _sample_coordinates(shape, n_evals, rng, replace=True)

    items_to_check = []
    for in_path in diff_inputs:
        for idx in idx_per_input[in_path]:
            idx = tuple(int(i) for i in idx)
            for out_path in diff_outputs:
                items_to_check.append((in_path, out_path, idx))

    return items_to_check


def check_endpoint_gradients(
    endpoint_functions: dict[str, Callable],
    inputs: dict[str, Any],
    endpoint: str,
    outputs: dict[str, Any],
    *,
    diff_inputs: list[str],
    diff_outputs: list[str],
    max_evals: int,
    max_output_samples: int | None = None,
    eps: float | Mapping[str, float],
    rtol: float,
    rng: np.random.RandomState,
    output_rng: np.random.RandomState | None = None,
    show_progress: bool,
) -> tuple[list[GradientCheckResult], int]:
    """Check gradients of an endpoint against a finite difference approximation."""
    failures = []

    if endpoint == "jacobian":
        _jacobian_via_grad = _jacobian_via_jacobian
    elif endpoint == "jacobian_vector_product":
        _jacobian_via_grad = _jacobian_via_jvp
    elif endpoint == "vector_jacobian_product":
        _jacobian_via_grad = _jacobian_via_vjp
    else:
        raise AssertionError(f"Unknown endpoint {endpoint}")

    items_to_check = _sample_indices(inputs, diff_inputs, diff_outputs, max_evals, rng)
    num_evals = 0

    # Indices this run will ask for, per path pair. The VJP sweep answers for
    # all of them in one pass, so it needs to know them up front.
    sampled_by_pair: dict[tuple[str, str], tuple] = {}
    for in_path, out_path, idx in items_to_check:
        sampled_by_pair.setdefault((in_path, out_path), ())
        sampled_by_pair[(in_path, out_path)] += (tuple(idx),)

    sampled_outputs_by_pair: dict[
        tuple[str, str], tuple[tuple[int, ...], ...] | None
    ] = {}
    if endpoint == "vector_jacobian_product" and max_output_samples is not None:
        actual_output_rng = output_rng if output_rng is not None else rng
        for in_path, out_path in sampled_by_pair:
            out_val = get_at_path(outputs, out_path)
            out_shape = np.shape(out_val)
            n_output_elements = int(np.prod(out_shape, dtype=int)) if out_shape else 1
            if max_output_samples < n_output_elements:
                sampled_outputs_by_pair[(in_path, out_path)] = tuple(
                    _sample_coordinates(
                        out_shape,
                        max_output_samples,
                        actual_output_rng,
                        replace=False,
                    )
                )
            else:
                sampled_outputs_by_pair[(in_path, out_path)] = None
    else:
        for in_path, out_path in sampled_by_pair:
            sampled_outputs_by_pair[(in_path, out_path)] = None

    try:
        with Progress(disable=not show_progress) as progress:
            subtask = progress.add_task(
                f"Checking gradients for {endpoint}...", total=len(items_to_check)
            )

            for in_path, out_path, idx in items_to_check:
                num_evals += 1

                failure = None
                try:
                    result_apply = _jacobian_via_apply(
                        endpoint_functions,
                        inputs,
                        in_path,
                        out_path,
                        idx,
                        eps=eps[in_path] if isinstance(eps, Mapping) else eps,
                    )
                    if endpoint == "vector_jacobian_product":
                        col_indices = sampled_outputs_by_pair.get((in_path, out_path))
                        grad_kwargs = {
                            "outputs": outputs,
                            "sampled_input_idx": sampled_by_pair[(in_path, out_path)],
                            "sampled_output_idx": col_indices,
                        }
                    else:
                        col_indices = None
                        grad_kwargs = {}
                    result_grad = _jacobian_via_grad(
                        endpoint_functions,
                        inputs,
                        in_path,
                        out_path,
                        idx,
                        **grad_kwargs,
                    )
                except Exception as e:  # noqa: BLE001 - user endpoint code; reported as a failure
                    tb = traceback.extract_tb(e.__traceback__)
                    exc_info = f"{type(e).__name__}: '{e}' in file {tb[-1].filename}, line {tb[-1].lineno}"
                    failure = GradientCheckResult(
                        in_path=in_path,
                        out_path=out_path,
                        idx=idx,
                        ref_val=None,
                        grad_val=None,
                        exception=exc_info,
                    )
                else:
                    if col_indices is not None:
                        reference = np.asarray(result_apply)
                        ref_val = np.asarray([reference[c] for c in col_indices])
                        grad_val = np.asarray(result_grad)
                    else:
                        ref_val = result_apply
                        grad_val = result_grad

                    if not np.allclose(ref_val, grad_val, atol=1e-8, rtol=rtol):
                        failure = GradientCheckResult(
                            in_path=in_path,
                            out_path=out_path,
                            idx=idx,
                            ref_val=ref_val,
                            grad_val=grad_val,
                            exception=None,
                        )

                if failure:
                    failures.append(failure)
                    progress.update(
                        subtask,
                        description=f"Checking gradients for {endpoint}... (failures: {len(failures)})",
                    )

                progress.update(subtask, advance=1)

    except BaseException as e:
        # Sometimes, Pydantic re-raises exceptions as Pydantic<...>Exception so we check the string representation
        is_interrupt = isinstance(e, KeyboardInterrupt) or "KeyboardInterrupt" in str(e)
        if not is_interrupt:
            raise
        print("Interrupted")

    return failures, num_evals


def check_gradients(
    api_module: ModuleType,
    inputs: dict[str, Any],
    *,
    input_paths: Sequence[str] | None = None,
    output_paths: Sequence[str] | None = None,
    base_dir: Path | None = None,
    endpoints: Sequence[GradientEndpointName] | None = None,
    max_evals: int = 1000,
    max_output_samples: int | None = None,
    eps: float | Mapping[str, float] = 1e-4,
    eps_for: Mapping[str, float] | None = None,
    rtol: float = 0.1,
    seed: int | None = None,
    show_progress: bool = True,
) -> Iterator[tuple[str, list[GradientCheckResult], int]]:
    """Returns an iterator that checks gradients of endpoints against a finite difference approximation.

    Args:
        api_module: The module containing the Tesseract endpoints.
        inputs: The inputs to apply to evaluate gradients at.
        input_paths: The input paths to check. If not provided, all differentiable paths are checked.
        output_paths: The output paths to check. If not provided, all differentiable paths are checked.
        base_dir: The base directory to resolve relative paths.
        endpoints: The gradient endpoints to check. If not provided, all available endpoints are checked.
        max_evals: The target number of input elements to sample, split across
            ``input_paths`` in proportion to their size.
        max_output_samples: Maximum number of output elements sampled when checking the
            vector_jacobian_product endpoint. If None, all output elements are checked
            exhaustively.
        eps: The step size to use for finite differences, as an absolute
            perturbation. A single float is applied unscaled to every
            differentiated input; a mapping gives one step per input path,
            which is what inputs of differing magnitude need, and must name
            every path being checked.
        eps_for: Step sizes for some input paths, overriding a float ``eps``
            for those paths only. Every other path uses ``eps``.
        rtol: The relative tolerance to use for comparison.
        seed: The random seed to use for sampling. If not provided, a random seed is used.
        show_progress: Whether to show a progress bar.
    """
    if max_output_samples is not None and max_output_samples <= 0:
        raise ValueError("max_output_samples must be greater than 0")

    # We apply a global cache to these functions to avoid hashing `inputs` multiple times,
    # so we need to clear the cache before each run.
    _jacobian_via_apply.clear_cache()
    _jacobian_via_jacobian.clear_cache()
    _jacobian_via_jvp.clear_cache()
    _jacobian_via_vjp.clear_cache()

    # Get available endpoints
    endpoint_functions = {func.__name__: func for func in create_endpoints(api_module)}
    available_endpoints = [
        func_name
        for func_name in endpoint_functions
        if func_name in get_args(GradientEndpointName)
    ]

    if not available_endpoints:
        raise ValueError(f"No gradient endpoints found in {api_module.__name__}")

    if not endpoints:
        endpoints = available_endpoints

    for endpoint in endpoints:
        if endpoint not in available_endpoints:
            raise ValueError(f"Endpoint {endpoint} not found in {api_module.__name__}")

    # Load + dump inputs to ensure they are valid + normalized
    InputSchema = get_input_schema(endpoint_functions["apply"])
    loaded_inputs = InputSchema.model_validate(inputs, context={"base_dir": base_dir})
    inputs = loaded_inputs.inputs.model_dump()
    outputs = endpoint_functions["apply"](loaded_inputs).model_dump()

    # Get differentiable paths
    diff_inputs, diff_outputs = get_differentiable_paths(
        endpoint_functions["apply"],
        inputs,
        outputs,
    )

    if not input_paths:
        input_paths = diff_inputs

    for path in input_paths:
        if path not in diff_inputs:
            raise ValueError(
                f"Input path {path} not found in differentiable paths ({diff_inputs})"
            )

    if not output_paths:
        output_paths = diff_outputs

    if eps_for:
        if isinstance(eps, Mapping):
            raise ValueError(
                f"eps_for cannot be combined with a dict-valued eps (got eps={eps})."
            )
        unknown = [path for path in eps_for if path not in input_paths]
        if unknown:
            raise ValueError(
                f"eps_for names input path(s) that are not being checked: "
                f"{', '.join(unknown)}"
            )
        eps = {path: eps_for.get(path, eps) for path in input_paths}

    if isinstance(eps, Mapping):
        missing = [path for path in input_paths if path not in eps]
        if missing:
            raise ValueError(
                f"eps is missing a step size for input path(s): {', '.join(missing)}"
            )
        unknown = [path for path in eps if path not in input_paths]
        if unknown:
            raise ValueError(
                f"eps names input path(s) that are not being checked: "
                f"{', '.join(unknown)}"
            )

    for path in output_paths:
        if path not in diff_outputs:
            raise ValueError(
                f"Output path {path} not found in differentiable paths ({diff_outputs})"
            )

    # Check gradients for each endpoint separately
    rng = np.random.RandomState(seed)
    output_rng = np.random.RandomState(seed)

    for endpoint in endpoints:
        failures, num_evals = check_endpoint_gradients(
            endpoint_functions,
            inputs,
            endpoint,
            outputs=outputs,
            diff_inputs=input_paths,
            diff_outputs=output_paths,
            max_evals=max_evals,
            max_output_samples=max_output_samples,
            eps=eps,
            rtol=rtol,
            rng=rng,
            output_rng=output_rng,
            show_progress=show_progress,
        )
        yield endpoint, failures, num_evals


class CheckGradientsSpec(BaseModel):
    """Request for the ``check_gradients`` endpoint.

    Mirrors the options of ``tesseract-runtime check-gradients``.
    """

    payload: dict[str, Any]
    input_paths: list[str] | None = None
    output_paths: list[str] | None = None
    endpoints: list[GradientEndpointName] | None = None
    eps: float = 1e-4
    eps_for: dict[str, float] | None = None
    rtol: float = 0.1
    max_evals: int = 1000
    max_output_samples: int | None = None
    max_failures: int = 10
    seed: int | None = None


class EndpointGradientCheckSummary(BaseModel):
    """Outcome of the gradient check for one endpoint."""

    endpoint: str
    num_failures: int
    num_evals: int


class CheckGradientsOutputSchema(BaseModel):
    """Output schema for the ``check_gradients`` endpoint.

    Attributes:
        status: "passed" if every checked endpoint agreed with finite differences.
        message: Human-readable report, including the first failures per endpoint.
        seed: The seed used to sample indices, so a failing check can be rerun exactly.
        results: Failure and evaluation counts per checked endpoint.
    """

    status: Literal["passed", "failed"]
    message: str
    seed: int
    results: list[EndpointGradientCheckSummary]


def _format_endpoint_report(
    endpoint: str,
    failures: list[GradientCheckResult],
    num_evals: int,
    max_failures: int,
) -> list[str]:
    if not failures:
        return [
            f"✅ Gradient check for {endpoint} passed ✅ ({len(failures)} failures / {num_evals} checks)"
        ]

    lines = [
        "",
        f"⚠️ Gradient check for {endpoint} failed ⚠️ ({len(failures)} failures / {num_evals} checks)",
    ]
    printed_failures = min(len(failures), max_failures)
    lines.append(f"First {printed_failures} failures:")
    for failure in failures[:printed_failures]:
        lines.append(
            f"  Input path: '{failure.in_path}', Output path: '{failure.out_path}', Index: {failure.idx}"
        )
        if failure.exception:
            lines.append(f"  Encountered exception: {failure.exception}")
        else:
            lines.append(f"  {endpoint} value: {failure.grad_val}")
            lines.append(f"  Finite difference value: {failure.ref_val}")
        lines.append("")
    return lines


def run_gradient_check(
    api_module: ModuleType,
    spec: CheckGradientsSpec,
    *,
    base_dir: Path | None = None,
    show_progress: bool = False,
) -> CheckGradientsOutputSchema:
    """Check gradients as requested by ``spec`` and summarize the outcome.

    Shared by the ``check_gradients`` endpoint and ``tesseract-runtime check-gradients``.
    If ``spec.seed`` is None, a seed is drawn here and reported back, so that
    a failing check can be reproduced.
    """
    seed = spec.seed if spec.seed is not None else secrets.randbits(32)

    result_iter = check_gradients(
        api_module,
        spec.payload,
        base_dir=base_dir,
        input_paths=spec.input_paths,
        output_paths=spec.output_paths,
        endpoints=spec.endpoints,
        max_evals=spec.max_evals,
        max_output_samples=spec.max_output_samples,
        eps=spec.eps,
        eps_for=spec.eps_for,
        rtol=spec.rtol,
        seed=seed,
        show_progress=show_progress,
    )

    lines = []
    results = []
    for endpoint, failures, num_evals in result_iter:
        lines.extend(
            _format_endpoint_report(endpoint, failures, num_evals, spec.max_failures)
        )
        results.append(
            EndpointGradientCheckSummary(
                endpoint=endpoint, num_failures=len(failures), num_evals=num_evals
            )
        )

    failed = any(r.num_failures for r in results)
    if failed:
        lines.append("❌ Some gradient checks failed ❌")
        lines.append(f"To sample the same indices again, rerun with seed {seed}.")

    return CheckGradientsOutputSchema(
        status="failed" if failed else "passed",
        message="\n".join(lines),
        seed=seed,
        results=results,
    )


def make_check_gradients_endpoint(
    api_module: ModuleType,
) -> Callable[[CheckGradientsSpec], CheckGradientsOutputSchema]:
    """Create the ``check_gradients`` endpoint for a Tesseract API module."""

    def check_gradients(payload: CheckGradientsSpec) -> CheckGradientsOutputSchema:
        """Check gradient endpoints against a finite difference approximation of apply.

        Samples input elements, perturbs each one, and compares the resulting
        finite differences of apply against the jacobian,
        jacobian_vector_product and vector_jacobian_product endpoints.

        Note:
            This endpoint is designed for testing and CI/CD workflows.
            Passing and failing checks both return HTTP 200, with the outcome in ``status``.
        """
        config = get_config()
        base_dir = Path(config.input_path) if config.input_path else None
        return run_gradient_check(api_module, payload, base_dir=base_dir)

    return check_gradients
