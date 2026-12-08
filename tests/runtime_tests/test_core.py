# Copyright 2025 Pasteur Labs. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for validation logic in tesseract_runtime/core.py.

Test a couple of edge cases and failure modes regarding schema validation and AD inputs / outputs.
"""

import io
import os
import sys
from collections.abc import Sequence
from types import ModuleType

import numpy as np
import pytest
from pydantic import BaseModel, ValidationError, computed_field

from tesseract_core.runtime import Array, Differentiable, Float32
from tesseract_core.runtime.core import (
    create_endpoints,
    load_module_from_path,
    use_utf8_stdio,
)
from tesseract_core.runtime.tree_transforms import get_at_path


@pytest.fixture
def testmodule():
    class _InputSchema(BaseModel):
        array_seq: Sequence[Differentiable[Array[(3, 1), Float32]]]
        array_dict: dict[str, Differentiable[Array[(None,), Float32]]]
        scalar: Float32
        scalar_diff: Differentiable[Float32]

    class _OutputSchema(BaseModel):
        result_seq: Sequence[Differentiable[Array[(10,), Float32]]]
        result_arr: Array[(None,), Float32]

    class FakeModule(ModuleType):
        @property
        def InputSchema(self):
            return _InputSchema

        @property
        def OutputSchema(self):
            return _OutputSchema

        def apply(self, inputs):
            res_seq = [np.ones(10)] * 3
            res_float = np.zeros(5)
            return _OutputSchema(result_seq=res_seq, result_arr=res_float)

        def jacobian(self, inputs, jac_inputs, jac_outputs):
            out = {}
            for out_key in jac_outputs:
                out_shape = (10,)
                out[out_key] = {}
                for in_key in jac_inputs:
                    if in_key.startswith("array_seq"):
                        container, idx = in_key.split(".")
                        idx = int(idx[1:-1])
                    elif in_key.startswith("array_dict"):
                        container, idx = in_key.split(".")
                        idx = idx[1:-1]
                    else:
                        container = in_key
                        idx = None

                    if container == "array_seq":
                        out[out_key][in_key] = np.ones(
                            (*out_shape, *inputs.array_seq[idx].shape)
                        )
                    elif container == "array_dict":
                        out[out_key][in_key] = np.ones(
                            (*out_shape, *inputs.array_dict[idx].shape)
                        )
                    else:
                        out[out_key][in_key] = np.ones(out_shape)
            return out

        def jacobian_vector_product(
            self, inputs, jvp_inputs, jvp_outputs, tangent_vector
        ):
            out = {}
            for out_key in jvp_outputs:
                out_shape = (10,)
                out[out_key] = np.ones(out_shape)
            return out

        def vector_jacobian_product(
            self, inputs, vjp_inputs, vjp_outputs, cotangent_vector
        ):
            out = {}
            for in_key in vjp_inputs:
                if in_key.startswith("array_seq"):
                    container, idx = in_key.split(".")
                    idx = int(idx[1:-1])
                elif in_key.startswith("array_dict"):
                    container, idx = in_key.split(".")
                    idx = idx[1:-1]
                else:
                    container = in_key
                    idx = None

                if container == "array_seq":
                    out[in_key] = np.ones(inputs.array_seq[idx].shape)
                elif container == "array_dict":
                    out[in_key] = np.ones(inputs.array_dict[idx].shape)
                else:
                    out[in_key] = np.ones(())

            return out

        def abstract_eval(self, abstract_inputs):
            return {
                "result_seq": [{"shape": (10,), "dtype": "float32"}] * 3,
                "result_arr": {"shape": (5,), "dtype": "float32"},
            }

    return FakeModule("TestModule")


test_input = {
    "array_seq": [
        np.array([1.0, 2.0, 3.0]).reshape(3, 1),
        np.array([4.0, 5.0, 6.0]).reshape(3, 1),
    ],
    "array_dict": {"a": np.array([7.0, 8.0, 9.0, 10.0]), "b": np.array([11.0, 12.0])},
    "scalar": 1.0,
    "scalar_diff": np.array(2.0),
}
test_output = {
    "result_seq": [np.ones(10)] * 3,
    "result_arr": np.zeros(5),
}


def _recurse_pytree(pytree, func):
    if isinstance(pytree, dict):
        return {k: _recurse_pytree(v, func) for k, v in pytree.items()}
    elif isinstance(pytree, list | tuple):
        return [_recurse_pytree(v, func) for v in pytree]
    else:
        return func(pytree)


def _find_endpoint(endpoint_list, endpoint_name):
    for endpoint in endpoint_list:
        if endpoint.__name__ == endpoint_name:
            input_schema = endpoint.__annotations__.get("payload", None)
            output_schema = endpoint.__annotations__.get("return", None)
            return endpoint, input_schema, output_schema
    raise ValueError(f"Endpoint {endpoint_name} not found.")


def test_create_endpoints(testmodule):
    endpoints = create_endpoints(testmodule)
    assert endpoints


def test_apply_endpoint(testmodule):
    endpoints = create_endpoints(testmodule)

    apply_endpoint, EndpointSchema, _ = _find_endpoint(endpoints, "apply")
    assert apply_endpoint.__name__ == "apply"

    inputs = EndpointSchema.model_validate({"inputs": test_input})
    result = apply_endpoint(inputs)
    np.testing.assert_equal(result.model_dump(), test_output)


def test_apply_returns_model_with_computed_field():
    class _InputSchema(BaseModel):
        x: Differentiable[Array[(3,), Float32]]

    class _OutputSchema(BaseModel):
        y: Differentiable[Array[(3,), Float32]]

        @computed_field
        @property
        def total(self) -> float:
            return float(self.y.sum())

    class FakeModule(ModuleType):
        InputSchema = _InputSchema
        OutputSchema = _OutputSchema

        def apply(self, inputs):
            return _OutputSchema(y=2 * inputs.x)

    endpoints = create_endpoints(FakeModule("fake"))
    apply_endpoint, EndpointSchema, _ = _find_endpoint(endpoints, "apply")

    inputs = EndpointSchema.model_validate({"inputs": {"x": np.ones(3)}})
    result = apply_endpoint(inputs)
    assert result.model_dump()["total"] == 6.0


def test_apply_returns_dict(testmodule):
    # Mock the apply method to return a dictionary
    def apply(inputs):
        return test_output

    testmodule.apply = apply

    endpoints = create_endpoints(testmodule)

    apply_endpoint, EndpointSchema, _ = _find_endpoint(endpoints, "apply")
    assert apply_endpoint.__name__ == "apply"

    inputs = EndpointSchema.model_validate({"inputs": test_input})
    result = apply_endpoint(inputs)
    np.testing.assert_equal(result.model_dump(), test_output)


def test_abstract_eval_endpoint(testmodule):
    endpoints = create_endpoints(testmodule)

    abstract_eval_endpoint, EndpointSchema, _ = _find_endpoint(
        endpoints, "abstract_eval"
    )
    assert abstract_eval_endpoint.__name__ == "abstract_eval"

    def _array_to_shapedtype(obj):
        obj = np.asarray(obj)
        return {"shape": obj.shape, "dtype": str(obj.dtype)}

    inputs_shapedtype = _recurse_pytree(test_input, _array_to_shapedtype)
    inputs = EndpointSchema.model_validate({"inputs": inputs_shapedtype})
    result = abstract_eval_endpoint(inputs)
    assert result

    with pytest.raises(ValueError):
        failing_inputs_shapedtype = inputs_shapedtype.copy()
        failing_inputs_shapedtype["scalar"]["shape"] = (1, 2, 3)
        inputs = EndpointSchema.model_validate({"inputs": failing_inputs_shapedtype})


def test_schemas_contain_diffable_paths_extra(testmodule):
    endpoints = create_endpoints(testmodule)
    _, InputSchema, OutputSchema = _find_endpoint(endpoints, "apply")

    json_schema_in = InputSchema.model_json_schema()
    assert "differentiable_arrays" in json_schema_in
    assert json_schema_in["differentiable_arrays"].keys() == {
        "array_dict.{}",
        "array_seq.[]",
        "scalar_diff",
    }

    json_schema_out = OutputSchema.model_json_schema()
    assert "differentiable_arrays" in json_schema_out
    assert json_schema_out["differentiable_arrays"].keys() == {"result_seq.[]"}


@pytest.mark.parametrize(
    "gradient_inout",
    [
        # Valid combinations for jac_inputs and jac_outputs
        ({"array_seq.[0]", "array_dict.{a}", "scalar_diff"}, {"result_seq.[0]"}),
        ({"array_seq.[0]", "array_dict.{a}"}, {"result_seq.[0]"}),
        ({"array_seq.[0]", "array_seq.[1]"}, {"result_seq.[0]"}),
    ],
)
@pytest.mark.parametrize(
    "endpoint_name", ["jacobian", "jacobian_vector_product", "vector_jacobian_product"]
)
def test_gradient_endpoint(testmodule, gradient_inout, endpoint_name):
    endpoints = create_endpoints(testmodule)

    endpoint_func, EndpointSchema, _ = _find_endpoint(endpoints, endpoint_name)
    assert endpoint_func.__name__ == endpoint_name

    grad_inp, grad_out = gradient_inout

    if endpoint_name == "jacobian":
        inputs = {"inputs": test_input, "jac_inputs": grad_inp, "jac_outputs": grad_out}
    elif endpoint_name == "jacobian_vector_product":
        tangent_vector = {k: get_at_path(test_input, k) for k in grad_inp}
        inputs = {
            "inputs": test_input,
            "jvp_inputs": grad_inp,
            "jvp_outputs": grad_out,
            "tangent_vector": tangent_vector,
        }
    elif endpoint_name == "vector_jacobian_product":
        cotangent_vector = {k: get_at_path(test_output, k) for k in grad_out}
        inputs = {
            "inputs": test_input,
            "vjp_inputs": grad_inp,
            "vjp_outputs": grad_out,
            "cotangent_vector": cotangent_vector,
        }

    inputs = EndpointSchema.model_validate(inputs)
    result = endpoint_func(inputs)
    assert result


@pytest.mark.parametrize(
    "gradient_inout_invalid",
    [
        # -- Invalid jac_inputs, valid jac_outputs --
        # Unknown keys
        (
            "is not a differentiable input",
            {"array_seq.[0]", "array_dict.{a}", "scalar_diff", "invalid_key"},
            {"result_seq.[0]"},
        ),
        # Invalid container index
        (
            "is not a differentiable input",
            {"array_seq.[foobar]", "array_dict.{a}", "scalar_diff", "invalid_key"},
            {"result_seq.[0]"},
        ),
        # Non-existent container index
        (
            "array_seq.[100]",
            {"array_seq.[100]", "array_dict.{a}", "scalar_diff"},
            {"result_seq.[0]"},
        ),
        (
            "array_dict.{xyz}",
            {"array_seq.[0]", "array_dict.{xyz}", "scalar_diff"},
            {"result_seq.[0]"},
        ),
        # Non-differentiable keys
        (
            "is not a differentiable input",
            {"array_seq.[0]", "array_dict.{a}", "scalar"},
            {"result_seq.[0]"},
        ),
        # Container without index
        (
            "is not a differentiable input",
            {"array_seq", "array_dict.{a}", "scalar_diff"},
            {"result_seq.[0]"},
        ),
        (
            "is not a differentiable input",
            {"array_seq.[0]", "array_dict", "scalar_diff"},
            {"result_seq.[0]"},
        ),
        # Missing keys
        ("at least 1 item", set(), {"result_seq.[0]"}),
        # -- Valid jac_inputs, invalid jac_outputs --
        # Unknown keys
        (
            "is not a differentiable output",
            {"array_seq.[0]", "array_dict.{a}", "scalar_diff"},
            {"result_seq.[0]", "invalid_key"},
        ),
        # Non-differentiable keys
        (
            "is not a differentiable output",
            {"array_seq.[0]", "array_dict.{a}", "scalar_diff"},
            {"result_seq.[0]", "result_arr"},
        ),
        # Container without index
        (
            "is not a differentiable output",
            {"array_seq.[0]", "array_dict.{a}", "scalar_diff"},
            {"result_seq"},
        ),
        # Missing keys
        ("at least 1 item", {"scalar_diff"}, set()),
    ],
)
@pytest.mark.parametrize(
    "endpoint_name", ["jacobian", "jacobian_vector_product", "vector_jacobian_product"]
)
def test_gradient_endpoint_invalid(testmodule, gradient_inout_invalid, endpoint_name):
    endpoints = create_endpoints(testmodule)

    endpoint_func, EndpointSchema, _ = _find_endpoint(endpoints, endpoint_name)
    assert endpoint_func.__name__ == endpoint_name

    msg, grad_inp, grad_out = gradient_inout_invalid

    if endpoint_name == "jacobian":
        inputs = {"inputs": test_input, "jac_inputs": grad_inp, "jac_outputs": grad_out}
    elif endpoint_name == "jacobian_vector_product":
        tangent_vector = {}
        for k in grad_inp:
            try:
                tangent_vector[k] = get_at_path(test_input, k)
            except (KeyError, ValueError, IndexError):
                # Path is invalid, add a dummy value
                tangent_vector[k] = np.ones(10)
        inputs = {
            "inputs": test_input,
            "jvp_inputs": grad_inp,
            "jvp_outputs": grad_out,
            "tangent_vector": tangent_vector,
        }
    elif endpoint_name == "vector_jacobian_product":
        cotangent_vector = {}
        for k in grad_out:
            try:
                cotangent_vector[k] = get_at_path(test_output, k)
            except (KeyError, ValueError, IndexError):
                # Path is invalid, add a dummy value
                cotangent_vector[k] = np.ones(10)
        inputs = {
            "inputs": test_input,
            "vjp_inputs": grad_inp,
            "vjp_outputs": grad_out,
            "cotangent_vector": cotangent_vector,
        }

    with pytest.raises(ValidationError) as excinfo:
        inputs = EndpointSchema.model_validate(inputs)
        endpoint_func(inputs)

    assert msg in str(excinfo.value)


@pytest.mark.parametrize(
    "jac_inputs,jac_outputs,expected_msg",
    [
        (
            [42],
            ["result_seq.[0]"],
            "Differentiable input path must be a string, got 42 of type int",
        ),
        (
            ["scalar_diff"],
            [["result_seq", 0]],
            "Differentiable output path must be a string, got ['result_seq', 0] of type list",
        ),
        (
            [{"key": "x" * 100}],
            ["result_seq.[0]"],
            "Differentiable input path must be a string, got {'key': '"
            + "x" * 38
            + "... of type dict",
        ),
    ],
)
def test_gradient_endpoint_non_string_path(
    testmodule, jac_inputs, jac_outputs, expected_msg
):
    endpoints = create_endpoints(testmodule)
    _, EndpointSchema, _ = _find_endpoint(endpoints, "jacobian")

    with pytest.raises(ValidationError) as excinfo:
        EndpointSchema.model_validate(
            {"inputs": test_input, "jac_inputs": jac_inputs, "jac_outputs": jac_outputs}
        )
    assert [e["msg"] for e in excinfo.value.errors()] == [expected_msg]


@pytest.mark.parametrize(
    "endpoint_name", ["jacobian_vector_product", "vector_jacobian_product"]
)
@pytest.mark.parametrize("failure_mode", ["missing", "extra", "invalid"])
def test_gradient_endpoint_bad_tangent(testmodule, endpoint_name, failure_mode):
    endpoints = create_endpoints(testmodule)

    endpoint_func, EndpointSchema, _ = _find_endpoint(endpoints, endpoint_name)
    assert endpoint_func.__name__ == endpoint_name

    grad_inp = {"array_seq.[0]", "array_dict.{a}", "scalar_diff"}
    grad_out = {"result_seq.[0]"}

    if endpoint_name == "jacobian_vector_product":
        if failure_mode == "missing":
            tangent_vector = {}
            msg = "Expected tangent vector with keys"
        elif failure_mode == "extra":
            tangent_vector = {k: get_at_path(test_input, k) for k in grad_inp}
            tangent_vector["invalid_key"] = np.ones(10)
            msg = "'invalid_key' is not a differentiable input"
        elif failure_mode == "invalid":
            tangent_vector = {k: "ahoy" for k in grad_inp}
            msg = "Could not parse value as a numeric array"

        inputs = {
            "inputs": test_input,
            "jvp_inputs": grad_inp,
            "jvp_outputs": grad_out,
            "tangent_vector": tangent_vector,
        }

    elif endpoint_name == "vector_jacobian_product":
        if failure_mode == "missing":
            cotangent_vector = {}
            msg = "Expected cotangent vector with keys"
        elif failure_mode == "extra":
            cotangent_vector = {k: get_at_path(test_output, k) for k in grad_out}
            cotangent_vector["invalid_key"] = np.ones(10)
            msg = "'invalid_key' is not a differentiable output"
        elif failure_mode == "invalid":
            cotangent_vector = {k: "ahoy" for k in grad_out}
            msg = "Could not parse value as a numeric array"

        inputs = {
            "inputs": test_input,
            "vjp_inputs": grad_inp,
            "vjp_outputs": grad_out,
            "cotangent_vector": cotangent_vector,
        }

    with pytest.raises(ValidationError, match=msg):
        inputs = EndpointSchema.model_validate(inputs)
        endpoint_func(inputs)


def test_use_utf8_stdio(monkeypatch):
    for name in ("stdout", "stderr"):
        monkeypatch.setattr(sys, name, io.TextIOWrapper(io.BytesIO(), encoding="ascii"))
    use_utf8_stdio()
    assert sys.stdout.encoding == sys.stderr.encoding == "utf-8"
    print("\N{GREEK SMALL LETTER RHO}")


@pytest.mark.parametrize("outer_pythonpath", [None, "/opt/elsewhere"])
def test_load_module_from_path_restores_pythonpath_on_failure(
    tmp_path, monkeypatch, outer_pythonpath
):
    if outer_pythonpath is None:
        monkeypatch.delenv("PYTHONPATH", raising=False)
    else:
        monkeypatch.setenv("PYTHONPATH", outer_pythonpath)
    api_file = tmp_path / "tesseract_api.py"
    api_file.write_text("raise RuntimeError('broken')\n")

    with pytest.raises(ImportError):
        load_module_from_path(api_file)
    assert os.environ.get("PYTHONPATH") == outer_pythonpath
