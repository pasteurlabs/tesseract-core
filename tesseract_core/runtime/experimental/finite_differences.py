# Copyright 2025 Pasteur Labs. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Finite difference utilities for automatic differentiation.

These provide a simple way to make any Tesseract differentiable without
implementing analytical gradients.

.. note::

    These are experimental and the API may change in future releases.
"""

import warnings
from collections.abc import Callable, Mapping
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike
from pydantic import BaseModel

from tesseract_core.runtime.testing.finite_differences import (
    _compute_central_diff_row,
    _compute_forward_diff_row,
    _dump_outputs,
    _step_too_small,
)
from tesseract_core.runtime.tree_transforms import get_at_path, set_at_path

FDAlgorithm = Literal["central", "forward", "stochastic"]

#: A single step size for every differentiated input, or one per input path.
#: Mirrors the ``eps`` accepted by
#: :func:`~tesseract_core.runtime.testing.finite_differences.check_gradients`.
EpsLike = float | Mapping[str, float]


def _resolve_eps(eps: EpsLike, in_paths: set[str]) -> dict[str, float]:
    """Expand ``eps`` into one step size per differentiated input path.

    A scalar applies to every path, which is the default and keeps the cost of
    the stochastic and JVP algorithms unchanged. A mapping must name every path
    in ``in_paths`` and nothing else, so that a typo in a path is an error
    rather than a silent fallback to the default step.

    The validation matches ``check_gradients`` in the testing module: same rule,
    same ``ValueError``.
    """
    if not isinstance(eps, Mapping):
        return dict.fromkeys(in_paths, float(eps))

    missing = sorted(in_paths - eps.keys())
    if missing:
        raise ValueError(
            f"eps is missing a step size for input path(s): {', '.join(missing)}"
        )

    unknown = sorted(eps.keys() - in_paths)
    if unknown:
        raise ValueError(
            f"eps names input path(s) that are not being differentiated: "
            f"{', '.join(unknown)}"
        )

    return {path: float(eps[path]) for path in in_paths}


def finite_difference_jacobian(
    apply_fn: Callable,
    inputs: BaseModel,
    jac_inputs: set[str],
    jac_outputs: set[str],
    *,
    algorithm: FDAlgorithm = "central",
    eps: EpsLike = 1e-4,
    num_samples: int | None = None,
    seed: int | None = None,
) -> dict[str, dict[str, ArrayLike]]:
    """Compute the Jacobian of a Tesseract apply function using finite differences.

    This function provides a generic way to make any Tesseract differentiable
    by computing gradients numerically. It can be used directly as the implementation
    of a ``jacobian`` endpoint.

    Args:
        apply_fn: The Tesseract's apply function with signature ``apply(inputs) -> outputs``.
        inputs: The input data at which to compute the Jacobian.
        jac_inputs: Set of input paths to differentiate with respect to.
        jac_outputs: Set of output paths to compute derivatives of.
        algorithm: The finite difference algorithm to use. Options are
            ``"central"`` (central differences, most accurate, 2 evaluations per element),
            ``"forward"`` (forward differences, faster, 1 extra evaluation per element), or
            ``"stochastic"`` (SPSA algorithm, scales better to high-dimensional inputs).
        eps: The step size for finite differences, as an absolute
            perturbation. A single float is applied unscaled to every
            differentiated input; a mapping gives one step per input path,
            which is what inputs of differing magnitude need, and must name
            every path being differentiated and no others.
        num_samples: Number of random samples for the stochastic algorithm.
            Only used when ``algorithm="stochastic"``. Defaults to ``max(10, sqrt(n))``
            where ``n`` is the total number of input elements, providing O(sqrt(n))
            cost instead of O(n) for full finite differences.
        seed: Random seed for reproducibility (only used with ``algorithm="stochastic"``).

    Returns:
        A nested dictionary with structure ``{output_path: {input_path: jacobian_array}}``,
        where each jacobian_array has shape ``(*output_shape, *input_shape)``.

    Example:
        In a Tesseract's ``tesseract_api.py``::

            from tesseract_core.runtime.experimental import finite_difference_jacobian


            def jacobian(
                inputs: InputSchema,
                jac_inputs: set[str],
                jac_outputs: set[str],
            ):
                return finite_difference_jacobian(
                    apply, inputs, jac_inputs, jac_outputs
                )

    .. note::

        This function is experimental and its API may change in future releases.
        It is useful for prototyping or when analytical gradients are difficult
        to derive, but numerical differentiation is generally less accurate and
        more computationally expensive than analytical methods.
    """
    inputs_dict = inputs.model_dump()
    eps = _resolve_eps(eps, jac_inputs)

    # Get reference outputs for shape information and for forward differences
    base_outputs = _dump_outputs(apply_fn(inputs))

    # Build the result structure
    result: dict[str, dict[str, ArrayLike]] = {}
    for out_path in jac_outputs:
        result[out_path] = {}
        out_val = get_at_path(base_outputs, out_path)
        out_shape = np.asarray(out_val).shape

        for in_path in jac_inputs:
            in_val = get_at_path(inputs_dict, in_path)
            in_arr = np.asarray(in_val)
            in_shape = in_arr.shape

            # Initialize Jacobian with shape (*output_shape, *input_shape)
            jac_shape = (*out_shape, *in_shape) if in_shape else out_shape
            result[out_path][in_path] = np.zeros(jac_shape, dtype=np.float64)

    if algorithm == "stochastic":
        _compute_jacobian_stochastic(
            apply_fn,
            inputs,
            inputs_dict,
            base_outputs,
            jac_inputs,
            jac_outputs,
            result,
            eps=eps,
            num_samples=num_samples,
            seed=seed,
        )
    else:
        _compute_jacobian_elementwise(
            apply_fn,
            inputs,
            inputs_dict,
            base_outputs,
            jac_inputs,
            jac_outputs,
            result,
            eps=eps,
            algorithm=algorithm,
        )

    return result


def _compute_jacobian_elementwise(
    apply_fn: Callable,
    inputs: BaseModel,
    inputs_dict: dict,
    base_outputs: dict,
    jac_inputs: set[str],
    jac_outputs: set[str],
    result: dict[str, dict[str, ArrayLike]],
    *,
    eps: dict[str, float],
    algorithm: FDAlgorithm,
) -> None:
    """Compute Jacobian by perturbing each input element individually."""
    input_schema = type(inputs)

    for in_path in jac_inputs:
        in_val = get_at_path(inputs_dict, in_path)
        in_arr = np.asarray(in_val)
        in_shape = in_arr.shape
        in_eps = eps[in_path]

        # Handle scalars
        indices = list(np.ndindex(in_shape)) if in_shape else [()]

        for idx in indices:
            for out_path in jac_outputs:
                if algorithm == "central":
                    grad = _compute_central_diff_row(
                        apply_fn,
                        inputs_dict,
                        input_schema,
                        in_path,
                        out_path,
                        idx,
                        in_eps,
                    )
                elif algorithm == "forward":
                    grad = _compute_forward_diff_row(
                        apply_fn,
                        inputs_dict,
                        base_outputs,
                        input_schema,
                        in_path,
                        out_path,
                        idx,
                        in_eps,
                    )
                else:
                    raise ValueError(f"Unknown algorithm {algorithm}")

                if idx:
                    result[out_path][in_path][(Ellipsis, *idx)] = grad
                else:
                    result[out_path][in_path][...] = grad


def _compute_jacobian_stochastic(
    apply_fn: Callable,
    inputs: BaseModel,
    inputs_dict: dict,
    base_outputs: dict,
    jac_inputs: set[str],
    jac_outputs: set[str],
    result: dict[str, dict[str, ArrayLike]],
    *,
    eps: dict[str, float],
    num_samples: int | None,
    seed: int | None,
) -> None:
    """Compute Jacobian using Simultaneous Perturbation Stochastic Approximation (SPSA).

    This algorithm estimates the Jacobian by:
    1. Generating random perturbation directions (Rademacher distributed: ±1)
    2. Computing the gradient approximation using these directions
    3. Averaging over multiple samples to reduce variance

    SPSA requires only 2 function evaluations per sample, regardless of the input
    dimension, making it efficient for high-dimensional inputs.
    """
    rng = np.random.RandomState(seed)

    # Collect all input arrays and their metadata
    input_info = {}
    total_input_elements = 0
    for in_path in jac_inputs:
        in_val = get_at_path(inputs_dict, in_path)
        in_arr = np.asarray(in_val)
        input_info[in_path] = {
            "array": in_arr,
            "shape": in_arr.shape,
            "size": in_arr.size if in_arr.shape else 1,
        }
        total_input_elements += input_info[in_path]["size"]

    # Default number of samples: use sqrt(n) which balances cost vs accuracy.
    # This gives O(sqrt(n)) evaluations instead of O(n) for full FD,
    # while still providing reasonable gradient estimates.
    if num_samples is None:
        num_samples = max(10, int(np.sqrt(total_input_elements)))

    # If num_samples >= total_input_elements, stochastic is no cheaper than
    # elementwise but less accurate. Fall back to central differences.
    if num_samples >= total_input_elements:
        _compute_jacobian_elementwise(
            apply_fn,
            inputs,
            inputs_dict,
            base_outputs,
            jac_inputs,
            jac_outputs,
            result,
            eps=eps,
            algorithm="central",
        )
        return

    # Collect output shapes
    output_info = {}
    for out_path in jac_outputs:
        out_val = get_at_path(base_outputs, out_path)
        out_arr = np.asarray(out_val)
        output_info[out_path] = {
            "shape": out_arr.shape,
            "size": out_arr.size if out_arr.shape else 1,
        }

    # Accumulate Jacobian estimates
    for _ in range(num_samples):
        # Generate random perturbation directions (Rademacher: ±1)
        perturbations = {}
        for in_path, info in input_info.items():
            perturbation_size = None if info["shape"] == () else info["shape"]
            perturbations[in_path] = rng.choice(
                np.array([-1, 1], dtype=info["array"].dtype), size=perturbation_size
            )

        # Compute perturbed inputs
        inputs_plus_dict = inputs_dict.copy()
        inputs_minus_dict = inputs_dict.copy()

        applied_steps = {}
        for in_path, delta in perturbations.items():
            in_arr = input_info[in_path]["array"]
            # eps in the input's dtype keeps scalar inputs in that dtype on NumPy 1.x
            in_eps = in_arr.dtype.type(eps[in_path])
            plus = in_arr + in_eps * delta
            minus = in_arr - in_eps * delta
            applied_steps[in_path] = (plus - minus).real.astype(np.float64)
            frozen = applied_steps[in_path] == 0
            if np.any(frozen):
                spacing = float(np.max(np.spacing(np.abs(in_arr[frozen]))))
                raise _step_too_small(eps[in_path], f"input '{in_path}'", spacing)
            inputs_plus_dict = set_at_path(inputs_plus_dict, {in_path: plus})
            inputs_minus_dict = set_at_path(inputs_minus_dict, {in_path: minus})

        # Evaluate function at perturbed points
        outputs_plus = _dump_outputs(
            apply_fn(type(inputs).model_validate(inputs_plus_dict))
        )
        outputs_minus = _dump_outputs(
            apply_fn(type(inputs).model_validate(inputs_minus_dict))
        )

        # Update Jacobian estimate for each (output, input) pair
        for out_path in jac_outputs:
            out_plus = np.asarray(get_at_path(outputs_plus, out_path))
            out_minus = np.asarray(get_at_path(outputs_minus, out_path))
            out_delta = out_plus - out_minus

            # The step taken along each input carries that input's own eps, so
            # the difference quotient is formed per input rather than once for
            # the whole simultaneous perturbation.
            for in_path in jac_inputs:
                step = applied_steps[in_path]

                # SPSA gradient estimate: (f(x+h) - f(x-h)) / step[j], where step is
                # (x+h) - (x-h) after rounding to the input's dtype.
                # We accumulate and average over samples
                if input_info[in_path]["shape"]:
                    # For each output element, divide by each input perturbation
                    # Result shape: (*output_shape, *input_shape)
                    jac_contrib = np.outer(out_delta.ravel(), 1.0 / step.ravel())
                    jac_contrib = jac_contrib.reshape(
                        *output_info[out_path]["shape"], *input_info[in_path]["shape"]
                    )
                else:
                    # Scalar input
                    jac_contrib = out_delta / step

                result[out_path][in_path] += jac_contrib / num_samples


#: Relative direction error of the applied JVP perturbation above which a
#: warning is raised. Rounding to the input dtype can rotate the perturbation
#: away from the tangent; the scale along the tangent is corrected exactly,
#: the rotation is not.
_JVP_DIRECTION_TOLERANCE = 0.01


def _jvp_applied_step(
    applied_steps: list[np.ndarray], tangents: list[np.ndarray], eps: float
) -> float:
    """Length of the step a JVP perturbation took along its tangent.

    The JVP perturbs every input at once along ``eps * tangent``, and rounding
    to each input's dtype changes the step per component, so there is no
    single applied step like the Jacobian and VJP helpers have. The
    least-squares scale ``s`` with ``applied ~= s * tangent`` is the length of
    the step that was taken along the requested direction, and is what the
    difference quotient has to be divided by.

    ``applied_steps`` holds ``plus - reference`` per input (the full
    perturbation for central differences, the one-sided step for forward),
    already rounded to the input's dtype.
    """
    dtype = np.result_type(np.float64, *applied_steps, *tangents)
    step = np.concatenate([np.ravel(a) for a in applied_steps], dtype=dtype)
    tangent = np.concatenate([np.ravel(t) for t in tangents], dtype=dtype)
    # Components whose requested step rounded to zero carry no information;
    # leaving them out keeps them from dragging the fitted scale down.
    active = step != 0
    step_masked = step[active]
    tan_masked = tangent[active]
    scale = (np.vdot(tan_masked, step_masked) / np.vdot(tan_masked, tan_masked)).real
    if not np.isfinite(scale) or scale <= 0:
        raise _step_too_small(eps, "any input along the tangent")

    intended = scale * tangent
    direction_error = np.linalg.norm(step - intended) / np.linalg.norm(intended)
    if direction_error > _JVP_DIRECTION_TOLERANCE:
        warnings.warn(
            "finite_difference_jvp: rounding to the input dtype moved the perturbation "
            f"off the tangent, so the JVP may be off by about {direction_error:.0%} "
            f"(eps={eps}). Try a larger eps or a per-input eps.",
            RuntimeWarning,
            stacklevel=3,
        )
    return float(scale)


def finite_difference_jvp(
    apply_fn: Callable,
    inputs: BaseModel,
    jvp_inputs: set[str],
    jvp_outputs: set[str],
    tangent_vector: dict[str, ArrayLike],
    *,
    algorithm: FDAlgorithm = "central",
    eps: EpsLike = 1e-4,
) -> dict[str, ArrayLike]:
    """Compute the Jacobian-vector product (JVP) using finite differences.

    The JVP computes ``J @ v`` where ``J`` is the Jacobian and ``v`` is the tangent vector.
    This is done efficiently using directional derivatives without computing the full Jacobian.

    Note: The ``"stochastic"`` algorithm is treated as ``"central"`` for JVP computation.
    JVP naturally requires only O(1) function evaluations regardless of input dimension
    (2 for central, 1 for forward), so stochastic estimation provides no benefit.

    Args:
        apply_fn: The Tesseract's apply function with signature ``apply(inputs) -> outputs``.
        inputs: The input data at which to compute the JVP.
        jvp_inputs: Set of input paths to differentiate with respect to.
        jvp_outputs: Set of output paths to compute derivatives of.
        tangent_vector: Dictionary mapping input paths to tangent arrays.
        algorithm: The finite difference algorithm to use. Options are
            ``"central"`` (most accurate, default) or ``"forward"`` (faster).
            The ``"stochastic"`` option is accepted but treated as ``"central"``.
        eps: The step size for finite differences, as an absolute
            perturbation. A single float is applied unscaled to every
            differentiated input; a mapping gives one step per input path,
            which is what inputs of differing magnitude need, and must name
            every path being differentiated and no others.

    Returns:
        Dictionary mapping output paths to JVP result arrays.

    Example:
        In a Tesseract's ``tesseract_api.py``::

            from tesseract_core.runtime.experimental import finite_difference_jvp


            def jacobian_vector_product(
                inputs: InputSchema,
                jvp_inputs: set[str],
                jvp_outputs: set[str],
                tangent_vector: dict[str, Any],
            ):
                return finite_difference_jvp(
                    apply, inputs, jvp_inputs, jvp_outputs, tangent_vector
                )

    .. note::

        This function is experimental and its API may change in future releases.
    """
    inputs_dict = inputs.model_dump()
    eps = _resolve_eps(eps, jvp_inputs)

    # Stochastic algorithm is treated as central for JVP since JVP already
    # achieves O(1) function evaluations via directional derivatives
    if algorithm == "stochastic":
        algorithm = "central"

    # A JVP is linear in the tangent, so inputs that share a step size can be
    # perturbed together and their directional derivatives summed afterwards.
    # A scalar eps leaves a single group, which is the original two evaluations.
    groups: dict[float, list[str]] = {}
    for in_path in jvp_inputs:
        groups.setdefault(eps[in_path], []).append(in_path)

    # A group whose tangents are all zero perturbs nothing, so its evaluations
    # would only add f(x) - f(x). Seeding one input per pass, as forward-mode
    # Jacobians do, would otherwise pay for every group on every pass.
    groups = {
        group_eps: group_paths
        for group_eps, group_paths in groups.items()
        if any(np.any(np.asarray(tangent_vector[p])) for p in group_paths)
    }

    base_outputs = None
    if algorithm == "forward" or not groups:
        base_outputs = _dump_outputs(apply_fn(inputs))

    if not groups:
        return {
            out_path: np.zeros_like(
                np.asarray(get_at_path(base_outputs, out_path)), dtype=np.float64
            )
            for out_path in jvp_outputs
        }

    result: dict[str, ArrayLike] = {}
    for group_eps, group_paths in groups.items():
        # Construct directional perturbation
        inputs_plus_dict = inputs_dict.copy()
        inputs_minus_dict = inputs_dict.copy()

        moved = False
        applied_steps = []
        tangents = []
        for in_path in group_paths:
            in_val = np.asarray(get_at_path(inputs_dict, in_path))
            tangent = np.asarray(tangent_vector[in_path], dtype=in_val.dtype)
            # eps in the input's dtype keeps scalar inputs in that dtype on NumPy 1.x
            in_eps = in_val.dtype.type(group_eps)

            plus = in_val + in_eps * tangent
            inputs_plus_dict = set_at_path(inputs_plus_dict, {in_path: plus})
            reference = in_val
            if algorithm == "central":
                reference = in_val - in_eps * tangent
                inputs_minus_dict = set_at_path(inputs_minus_dict, {in_path: reference})
            applied_steps.append(np.asarray(plus - reference))
            tangents.append(tangent)
            moved = moved or bool(np.any(plus != reference))

        # Each step-size group is one pair of evaluations, so the check is per group.
        if not moved:
            raise _step_too_small(group_eps, "any input along the tangent")

        denominator = _jvp_applied_step(applied_steps, tangents, group_eps)

        # Evaluate at perturbed points
        outputs_plus = _dump_outputs(
            apply_fn(type(inputs).model_validate(inputs_plus_dict))
        )

        if algorithm == "central":
            reference_outputs = _dump_outputs(
                apply_fn(type(inputs).model_validate(inputs_minus_dict))
            )
        else:
            reference_outputs = base_outputs

        for out_path in jvp_outputs:
            out_plus = np.asarray(get_at_path(outputs_plus, out_path))
            out_ref = np.asarray(get_at_path(reference_outputs, out_path))
            contribution = (out_plus - out_ref) / denominator
            if out_path in result:
                result[out_path] = result[out_path] + contribution
            else:
                result[out_path] = contribution

    return result


def finite_difference_vjp(
    apply_fn: Callable,
    inputs: BaseModel,
    vjp_inputs: set[str],
    vjp_outputs: set[str],
    cotangent_vector: dict[str, ArrayLike],
    *,
    algorithm: FDAlgorithm = "central",
    eps: EpsLike = 1e-4,
    num_samples: int | None = None,
    seed: int | None = None,
) -> dict[str, ArrayLike]:
    """Compute the vector-Jacobian product (VJP) using finite differences.

    The VJP computes ``v @ J`` where ``J`` is the Jacobian and ``v`` is the cotangent vector.

    Note: For ``"central"`` and ``"forward"`` algorithms, the VJP is computed by
    explicitly computing the Jacobian rows and contracting with the cotangent vector.
    This requires O(n_inputs) function evaluations, the same cost as computing the
    full Jacobian. For high-dimensional inputs, consider using ``algorithm="stochastic"``.

    Args:
        apply_fn: The Tesseract's apply function with signature ``apply(inputs) -> outputs``.
        inputs: The input data at which to compute the VJP.
        vjp_inputs: Set of input paths to differentiate with respect to.
        vjp_outputs: Set of output paths to compute derivatives of.
        cotangent_vector: Dictionary mapping output paths to cotangent arrays.
        algorithm: The finite difference algorithm to use. Options are
            ``"central"`` (most accurate), ``"forward"`` (faster), or
            ``"stochastic"`` (SPSA, better for high-dimensional inputs).
        eps: The step size for finite differences, as an absolute
            perturbation. A single float is applied unscaled to every
            differentiated input; a mapping gives one step per input path,
            which is what inputs of differing magnitude need, and must name
            every path being differentiated and no others.
        num_samples: Number of random samples for the stochastic algorithm.
            Only used when ``algorithm="stochastic"``. Defaults to ``max(10, sqrt(n))``
            where ``n`` is the total number of input elements.
        seed: Random seed for reproducibility (only used with ``algorithm="stochastic"``).

    Returns:
        Dictionary mapping input paths to VJP result arrays.

    Example:
        In a Tesseract's ``tesseract_api.py``::

            from tesseract_core.runtime.experimental import finite_difference_vjp


            def vector_jacobian_product(
                inputs: InputSchema,
                vjp_inputs: set[str],
                vjp_outputs: set[str],
                cotangent_vector: dict[str, Any],
            ):
                return finite_difference_vjp(
                    apply, inputs, vjp_inputs, vjp_outputs, cotangent_vector
                )

    .. note::

        This function is experimental and its API may change in future releases.
    """
    inputs_dict = inputs.model_dump()
    eps = _resolve_eps(eps, vjp_inputs)
    input_schema = type(inputs)

    # Initialize result
    result: dict[str, np.ndarray] = {}
    for in_path in vjp_inputs:
        in_val = get_at_path(inputs_dict, in_path)
        in_arr = np.asarray(in_val)
        result[in_path] = np.zeros_like(in_arr, dtype=np.float64)

    if algorithm == "stochastic":
        _compute_vjp_stochastic(
            apply_fn,
            inputs,
            inputs_dict,
            vjp_inputs,
            vjp_outputs,
            cotangent_vector,
            result,
            eps=eps,
            num_samples=num_samples,
            seed=seed,
        )
    else:
        # Only needed for forward differences
        base_outputs = (
            _dump_outputs(apply_fn(inputs)) if algorithm == "forward" else None
        )

        # VJP = sum over outputs of cotangent[output] @ J[output, input]
        # We need to compute each row of J (one per input element) and contract with cotangent
        for in_path in vjp_inputs:
            in_val = get_at_path(inputs_dict, in_path)
            in_arr = np.asarray(in_val)
            in_shape = in_arr.shape
            in_eps = eps[in_path]

            indices = list(np.ndindex(in_shape)) if in_shape else [()]

            for idx in indices:
                # Compute gradient and contract with cotangent for each output
                vjp_value = 0.0
                for out_path in vjp_outputs:
                    if algorithm == "central":
                        grad = _compute_central_diff_row(
                            apply_fn,
                            inputs_dict,
                            input_schema,
                            in_path,
                            out_path,
                            idx,
                            in_eps,
                        )
                    elif algorithm == "forward":
                        grad = _compute_forward_diff_row(
                            apply_fn,
                            inputs_dict,
                            base_outputs,
                            input_schema,
                            in_path,
                            out_path,
                            idx,
                            in_eps,
                        )
                    else:
                        raise ValueError(f"Unknown algorithm {algorithm}")
                    cotangent = np.asarray(cotangent_vector[out_path])
                    vjp_value += np.sum(cotangent * grad)

                if idx:
                    result[in_path][idx] = vjp_value
                else:
                    result[in_path] = np.float64(vjp_value)

    return result


def _compute_vjp_stochastic(
    apply_fn: Callable,
    inputs: BaseModel,
    inputs_dict: dict,
    vjp_inputs: set[str],
    vjp_outputs: set[str],
    cotangent_vector: dict[str, ArrayLike],
    result: dict[str, np.ndarray],
    *,
    eps: dict[str, float],
    num_samples: int | None,
    seed: int | None,
) -> None:
    """Compute VJP using Simultaneous Perturbation Stochastic Approximation (SPSA).

    For VJP, we want to compute v @ J for each input, which is:
        VJP[in_path] = sum over out_path of: cotangent[out_path] * J[out_path, in_path]

    Using SPSA, we can estimate this efficiently by:
    1. Generating random perturbation directions delta (Rademacher: ±1)
    2. Computing the cotangent-weighted output difference f(x + h) - f(x - h),
       with h = eps * delta
    3. Dividing it by the step (x + h) - (x - h) that the input's dtype applied

    This requires only 2 function evaluations per sample, regardless of dimension.
    """
    rng = np.random.RandomState(seed)

    # Collect input metadata
    input_info = {}
    total_input_elements = 0
    for in_path in vjp_inputs:
        in_val = get_at_path(inputs_dict, in_path)
        in_arr = np.asarray(in_val)
        input_info[in_path] = {
            "array": in_arr,
            "shape": in_arr.shape,
            "size": in_arr.size if in_arr.shape else 1,
        }
        total_input_elements += input_info[in_path]["size"]

    # Default number of samples: use sqrt(n) which balances cost vs accuracy.
    # This gives O(sqrt(n)) evaluations instead of O(n) for full FD,
    # while still providing reasonable gradient estimates.
    if num_samples is None:
        num_samples = max(10, int(np.sqrt(total_input_elements)))

    # If num_samples >= total_input_elements, stochastic is no cheaper than
    # elementwise but less accurate. Fall back to central differences.
    if num_samples >= total_input_elements:
        input_schema = type(inputs)
        for in_path in vjp_inputs:
            in_val = get_at_path(inputs_dict, in_path)
            in_arr = np.asarray(in_val)
            in_shape = in_arr.shape
            in_eps = eps[in_path]
            indices = list(np.ndindex(in_shape)) if in_shape else [()]
            for idx in indices:
                vjp_value = 0.0
                for out_path in vjp_outputs:
                    grad = _compute_central_diff_row(
                        apply_fn,
                        inputs_dict,
                        input_schema,
                        in_path,
                        out_path,
                        idx,
                        in_eps,
                    )
                    cotangent = np.asarray(cotangent_vector[out_path])
                    vjp_value += np.sum(cotangent * grad)
                if idx:
                    result[in_path][idx] = vjp_value
                else:
                    result[in_path] = np.float64(vjp_value)
        return

    # Accumulate VJP estimates
    for _ in range(num_samples):
        # Generate random perturbation directions (Rademacher: ±1)
        perturbations = {}
        for in_path, info in input_info.items():
            perturbation_size = None if info["shape"] == () else info["shape"]
            perturbations[in_path] = rng.choice(
                np.array([-1, 1], dtype=info["array"].dtype), size=perturbation_size
            )

        # Compute perturbed inputs
        inputs_plus_dict = inputs_dict.copy()
        inputs_minus_dict = inputs_dict.copy()

        applied_steps = {}
        for in_path, delta in perturbations.items():
            in_arr = input_info[in_path]["array"]
            # eps in the input's dtype keeps scalar inputs in that dtype on NumPy 1.x
            in_eps = in_arr.dtype.type(eps[in_path])
            plus = in_arr + in_eps * delta
            minus = in_arr - in_eps * delta
            applied_steps[in_path] = (plus - minus).real.astype(np.float64)
            frozen = applied_steps[in_path] == 0
            if np.any(frozen):
                spacing = float(np.max(np.spacing(np.abs(in_arr[frozen]))))
                raise _step_too_small(eps[in_path], f"input '{in_path}'", spacing)
            inputs_plus_dict = set_at_path(inputs_plus_dict, {in_path: plus})
            inputs_minus_dict = set_at_path(inputs_minus_dict, {in_path: minus})

        # Evaluate function at perturbed points
        outputs_plus = _dump_outputs(
            apply_fn(type(inputs).model_validate(inputs_plus_dict))
        )
        outputs_minus = _dump_outputs(
            apply_fn(type(inputs).model_validate(inputs_minus_dict))
        )

        # Compute weighted output difference (weighted by cotangent)
        # This is the directional derivative in the direction of the cotangent
        weighted_output_delta = 0.0
        for out_path in vjp_outputs:
            out_plus = np.asarray(get_at_path(outputs_plus, out_path))
            out_minus = np.asarray(get_at_path(outputs_minus, out_path))
            cotangent = np.asarray(cotangent_vector[out_path])
            weighted_output_delta += np.sum(cotangent * (out_plus - out_minus))

        # Update VJP estimate for each input.
        # The step taken along each input carries that input's own eps, so the
        # difference quotient is formed per input rather than once for the whole
        # simultaneous perturbation.
        for in_path in vjp_inputs:
            vjp_contrib = weighted_output_delta / applied_steps[in_path]
            result[in_path] += vjp_contrib / num_samples


def estimate_eps(
    apply_fn: Callable,
    inputs: BaseModel,
    input_paths: set[str],
    output_paths: set[str],
    *,
    rtol: float = 1e-3,
) -> dict[str, float]:
    """Estimate a finite difference step for each input path.

    The step starts at 1e-2 times the scale of the path (the root mean square
    of its values, or 1 if they are all zero) and shrinks tenfold until two
    successive central differences agree to ``rtol``. If none agree within six
    steps, it warns and keeps the first step.

    Args:
        apply_fn: The Tesseract's apply function with signature ``apply(inputs) -> outputs``.
        inputs: The input data at which to estimate the steps.
        input_paths: Set of input paths to estimate a step for.
        output_paths: Set of output paths whose differences must agree.
        rtol: How closely two successive differences must agree.

    Returns:
        Dictionary mapping input paths to steps, to pass as ``eps``.

    Example:
        Estimate the steps once and reuse them::

            eps = estimate_eps(apply, inputs, {"x"}, {"y"})
            jac = finite_difference_jacobian(apply, inputs, {"x"}, {"y"}, eps=eps)

    .. note::

        This function is experimental and its API may change in future releases.
    """
    inputs_dict = inputs.model_dump()

    steps = {}
    for in_path in input_paths:
        x = np.asarray(get_at_path(inputs_dict, in_path), dtype=np.float64)
        first = 1e-2 * (float(np.sqrt(np.mean(x**2))) or 1.0)
        tangent = {in_path: np.ones_like(x)}

        eps, previous = first, None
        for _ in range(6):
            current = finite_difference_jvp(
                apply_fn, inputs, {in_path}, output_paths, tangent, eps=eps
            )
            if previous is not None and all(
                np.allclose(current[p], previous[p], rtol=rtol, atol=0)
                for p in output_paths
            ):
                steps[in_path] = 10 * eps
                break
            eps, previous = eps / 10, current
        else:
            warnings.warn(
                f"No step for '{in_path}' gave agreeing differences; using {first}.",
                stacklevel=2,
            )
            steps[in_path] = first
    return steps
