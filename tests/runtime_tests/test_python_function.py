# Copyright 2025 Pasteur Labs. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

import multiprocessing
import pickle
import threading
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
from fastapi.testclient import TestClient
from pydantic import BaseModel, Field, ValidationError

from tesseract_core.runtime import Array, Differentiable, Float32
from tesseract_core.runtime.experimental import PythonFunction
from tesseract_core.runtime.serve import create_rest_api


class ConstraintInputs(BaseModel):
    signals: dict[str, Differentiable[Array[(None, None), Float32]]] = Field(
        description="Named signals, (batch, time)."
    )
    t: Array[(None,), Float32] | None = Field(None, description="Time grid, (time,).")


class ConstraintOutputs(BaseModel):
    residual: Differentiable[Array[(None, None), Float32]] = Field(
        description="Residual r, (batch, time)."
    )


Constraint = PythonFunction(
    ConstraintInputs, ConstraintOutputs, name="constraint", globals={"np": np}
)


class InputSchema(BaseModel):
    constraint: Constraint = Field(description="r(signals, t); zero when satisfied.")


class OutputSchema(BaseModel):
    constraint: Constraint


SOURCE = "def constraint(signals):\n    return -signals['h2']\n"
SIGNALS = {"h2": np.ones((2, 3), dtype=np.float32)}


def _resolve(document: dict, ref: str) -> dict:
    node = document
    for part in ref.removeprefix("#/").split("/"):
        node = node[part]
    return node


def _refs(node):
    if isinstance(node, dict):
        if "$ref" in node:
            yield node["$ref"]
        for value in node.values():
            yield from _refs(value)
    elif isinstance(node, list):
        for value in node:
            yield from _refs(value)


def test_json_schema():
    schema = InputSchema.model_json_schema()
    field = schema["properties"]["constraint"]
    assert field["type"] == "string"
    assert field["format"] == "python"
    assert field["description"] == "r(signals, t); zero when satisfied."

    signature = field["x-tesseract-function"]
    assert signature["name"] == "constraint"
    # In and Out are ordinary definitions, as if they were used as fields
    for key, Model in (("input", ConstraintInputs), ("output", ConstraintOutputs)):
        definition = _resolve(schema, signature[key]["$ref"])
        own_schema = Model.model_json_schema()
        assert definition["properties"] == own_schema["properties"]
        for ref in _refs(definition):
            _resolve(schema, ref)

    inputs = _resolve(schema, signature["input"]["$ref"])
    assert inputs["properties"]["t"]["description"] == "Time grid, (time,)."
    assert inputs["required"] == ["signals"]

    assert signature["globals"] == [
        {"name": "np", "kind": "module", "description": "NumPy"},
    ]


def _clip(x: np.ndarray, lower: float, *, upper: float | None = None) -> np.ndarray:
    """Clip x to [lower, upper]. A second sentence, not in the summary.

    Second paragraph.
    """
    return x


def _scale(q: "torch.Tensor", factor: "float" = 2.0) -> "torch.Tensor":  # noqa: F821
    return q * factor


def test_json_schema_describes_globals():
    Clipped = PythonFunction(
        ConstraintInputs,
        ConstraintOutputs,
        globals={"np": np, "clip": _clip, "Path": Path, "eps": 1e-6, "scale": _scale},
    )

    class Inputs(BaseModel):
        fn: Clipped

    described = Inputs.model_json_schema()["properties"]["fn"]["x-tesseract-function"]
    by_name = {entry["name"]: entry for entry in described["globals"]}
    assert [entry["name"] for entry in described["globals"]] == [
        "np",
        "clip",
        "Path",
        "eps",
        "scale",
    ]
    assert by_name["clip"] == {
        "name": "clip",
        "kind": "function",
        "signature": "clip(x: numpy.ndarray, lower: float, *, upper: float | None = None) -> numpy.ndarray",
        "description": "Clip x to [lower, upper].",
    }
    assert by_name["Path"]["kind"] == "class"
    # Postponed annotations are shown as written, not quoted
    assert (
        by_name["scale"]["signature"]
        == "scale(q: torch.Tensor, factor: float = 2.0) -> torch.Tensor"
    )
    assert by_name["eps"] == {"name": "eps", "kind": "float"}


def test_json_schema_without_globals():
    Bare = PythonFunction(ConstraintInputs, ConstraintOutputs)

    class Inputs(BaseModel):
        fn: Bare

    assert (
        "globals"
        not in Inputs.model_json_schema()["properties"]["fn"]["x-tesseract-function"]
    )


def test_call():
    inputs = InputSchema(constraint=SOURCE)
    # Optional inputs the function does not declare are not passed
    out = inputs.constraint(signals=SIGNALS, t=None)
    assert out.keys() == {"residual"}
    np.testing.assert_array_equal(out["residual"], -SIGNALS["h2"])

    dict_return = (
        "def constraint(signals, t):\n"
        "    assert t is None\n"
        "    return {'residual': signals['h2'] + 1}\n"
    )
    out = InputSchema(constraint=dict_return).constraint(signals=SIGNALS, t=None)
    np.testing.assert_array_equal(out["residual"], SIGNALS["h2"] + 1)

    var_keyword = (
        "def constraint(**inputs):\n    return np.full((1, 1), float(len(inputs)))\n"
    )
    out = InputSchema(constraint=var_keyword).constraint(signals=SIGNALS, t=None)
    np.testing.assert_array_equal(out["residual"], [[2.0]])


def test_call_passes_values_through():
    """Arguments and results are not validated, so they keep their type."""
    marker = object()
    source = "def constraint(signals):\n    return signals\n"
    out = InputSchema(constraint=source).constraint(signals=marker)
    assert out["residual"] is marker


def test_call_with_missing_output():
    class TwoOutputs(BaseModel):
        a: int
        b: int = 0

    Fn = PythonFunction(ConstraintInputs, TwoOutputs, name="constraint")

    class Inputs(BaseModel):
        fn: Fn

    only_b = "def constraint(signals):\n    return {'b': 1}\n"
    with pytest.raises(TypeError, match=r"did not return output\(s\) \['a'\]"):
        Inputs(fn=only_b).fn(signals=SIGNALS)

    bare = "def constraint(signals):\n    return 1\n"
    with pytest.raises(TypeError, match=r"must return a dict with keys \['a', 'b'\]"):
        Inputs(fn=bare).fn(signals=SIGNALS)

    # Outputs with a default may be left out
    only_a = "def constraint(signals):\n    return {'a': 1}\n"
    assert Inputs(fn=only_a).fn(signals=SIGNALS) == {"a": 1}


@pytest.mark.parametrize(
    "source, message",
    [
        (
            "def fn(signals):\n    pass\n",
            r"must define a function named 'constraint'; it defines functions \['fn'\]",
        ),
        (
            "def constraint(signals, dt):\n    pass\n",
            (
                r"takes parameter\(s\) \['dt'\], which are not inputs; "
                r"the inputs are \['signals', 't'\]"
            ),
        ),
        (
            "def constraint(t=None):\n    pass\n",
            r"must accept required input\(s\) \['signals'\]",
        ),
        ("def constraint(*args):\n    pass\n", r"may not take \*args"),
        (
            "def constraint(signals, /):\n    pass\n",
            r"may not take positional-only parameter 'signals'",
        ),
        (
            "def constraint(signals):\n    return (\n",
            r"SyntaxError: '\(' was never closed \(<PythonFunction constraint \w+>, line 2\)",
        ),
        (
            "import not_a_module_anywhere\n",
            r"ModuleNotFoundError: No module named 'not_a_module_anywhere'",
        ),
        (
            "scale = undefined_name\n",
            r"NameError: name 'undefined_name' is not defined",
        ),
        ("raise RuntimeError('boom')\n", r"RuntimeError: boom"),
    ],
)
def test_binding_errors(source, message):
    with pytest.raises(ValidationError, match=message) as excinfo:
        InputSchema(constraint=source)
    assert excinfo.value.errors()[0]["loc"] == ("constraint",)


def test_value_must_be_source():
    with pytest.raises(ValidationError, match="expected Python source code"):
        InputSchema(constraint=lambda signals: signals)


def test_traceback_points_at_source():
    source = "def constraint(signals):\n    return 1 / 0\n"
    with pytest.raises(ZeroDivisionError) as excinfo:
        InputSchema(constraint=source).constraint(signals=SIGNALS)
    frame = excinfo.traceback[-1]
    assert frame.path.startswith("<PythonFunction constraint ")
    assert str(frame.statement).strip() == "return 1 / 0"


def test_serialization_round_trip():
    inputs = InputSchema(constraint=SOURCE)
    assert inputs.model_dump() == {"constraint": SOURCE}
    assert InputSchema.model_validate_json(inputs.model_dump_json()) == inputs

    # An output of this type can feed an input of this type
    output = OutputSchema(constraint=inputs.constraint)
    assert output.constraint is inputs.constraint
    chained = InputSchema.model_validate_json(output.model_dump_json())
    np.testing.assert_array_equal(
        chained.constraint(signals=SIGNALS)["residual"], -SIGNALS["h2"]
    )


def test_bound_function_of_another_type_is_rebound():
    class OtherInputs(BaseModel):
        u: int

    Other = PythonFunction(OtherInputs, ConstraintOutputs, name="constraint")

    class Inputs(BaseModel):
        fn: Other

    bound = InputSchema(constraint=SOURCE).constraint
    with pytest.raises(ValidationError, match=r"\['signals'\], which are not inputs"):
        Inputs(fn=bound)


def test_pickle():
    fn = InputSchema(constraint=SOURCE).constraint
    restored = pickle.loads(pickle.dumps(fn))
    assert restored.source == SOURCE
    np.testing.assert_array_equal(restored(signals=SIGNALS)["residual"], -SIGNALS["h2"])
    # Modules in globals are pickled by name and imported again
    uses_np = "def constraint(signals):\n    return np.negative(signals['h2'])\n"
    restored = pickle.loads(pickle.dumps(InputSchema(constraint=uses_np).constraint))
    np.testing.assert_array_equal(restored(signals=SIGNALS)["residual"], -SIGNALS["h2"])


def test_pickle_unpicklable_global():
    Fn = PythonFunction(
        ConstraintInputs, ConstraintOutputs, globals={"lock": threading.Lock()}
    )

    class Inputs(BaseModel):
        fn: Fn

    fn = Inputs(fn="def fn(signals):\n    return signals['h2']\n").fn
    with pytest.raises(pickle.PicklingError, match="global 'lock' \\(lock\\)"):
        pickle.dumps(fn)


def _call_constraint(fn, signals):
    return fn(signals=signals)["residual"]


def test_spawned_process():
    fn = InputSchema(
        constraint="def constraint(signals):\n    return np.negative(signals['h2'])\n"
    ).constraint
    with multiprocessing.get_context("spawn").Pool(1) as pool:
        result = pool.apply(_call_constraint, (fn, SIGNALS))
    np.testing.assert_array_equal(result, -SIGNALS["h2"])


class ApiInputSchema(BaseModel):
    x: Differentiable[Array[(None, None), Float32]]
    constraint: Constraint = Field(description="r(signals, t)")


class ApiOutputSchema(BaseModel):
    y: Differentiable[Array[(None, None), Float32]]
    constraint: Constraint


@pytest.fixture
def api_module():
    module = ModuleType("tesseract_api_with_function")
    module.InputSchema = ApiInputSchema
    module.OutputSchema = ApiOutputSchema

    def apply(inputs):
        y = inputs.constraint(signals={"x": inputs.x})["residual"]
        return ApiOutputSchema(y=y, constraint=inputs.constraint)

    def abstract_eval(abstract_inputs):
        return {"y": abstract_inputs.x, "constraint": abstract_inputs.constraint}

    def jacobian(inputs, jac_inputs, jac_outputs):
        n = inputs.x.shape
        return {"y": {"x": np.ones((*n, *n), dtype=np.float32)}}

    def jacobian_vector_product(inputs, jvp_inputs, jvp_outputs, tangent_vector):
        return {"y": tangent_vector["x"]}

    def vector_jacobian_product(inputs, vjp_inputs, vjp_outputs, cotangent_vector):
        return {"x": cotangent_vector["y"]}

    for func in (
        apply,
        abstract_eval,
        jacobian,
        jacobian_vector_product,
        vector_jacobian_product,
    ):
        setattr(module, func.__name__, func)
    return module


def test_tesseract_api_schemas(api_module):
    client = TestClient(create_rest_api(api_module))
    openapi = client.get("/openapi.json").json()
    for ref in _refs(openapi):
        _resolve(openapi, ref)

    schemas = openapi["components"]["schemas"]
    endpoints = [
        "Apply",
        "AbstractEval",
        "Jacobian",
        "Jvp",
        "Vjp",
    ]
    for prefix in endpoints:
        field = schemas[f"{prefix}_ApiInputSchema"]["properties"]["constraint"]
        assert field["description"] == "r(signals, t)"
        assert field["x-tesseract-function"] == {
            "name": "constraint",
            "input": {"$ref": "#/components/schemas/ConstraintInputs"},
            "output": {"$ref": "#/components/schemas/ConstraintOutputs"},
            "globals": [{"name": "np", "kind": "module", "description": "NumPy"}],
        }
    # Arrays in the function's signature are not inputs of the Tesseract
    differentiable = schemas["ApplyInputSchema"]["differentiable_arrays"]
    assert differentiable.keys() == {"x"}


def test_tesseract_api_requests(api_module):
    client = TestClient(create_rest_api(api_module))
    x = {
        "object_type": "array",
        "shape": [1, 2],
        "dtype": "float32",
        "data": {"buffer": [[1.0, 2.0]], "encoding": "json"},
    }
    source = "def constraint(signals):\n    return 2 * signals['x']\n"

    response = client.post("/apply", json={"inputs": {"x": x, "constraint": source}})
    assert response.status_code == 200, response.text
    assert response.json()["y"]["data"]["buffer"] == [[2.0, 4.0]]
    assert response.json()["constraint"] == source

    vjp = {
        "inputs": {"x": x, "constraint": source},
        "vjp_inputs": ["x"],
        "vjp_outputs": ["y"],
        "cotangent_vector": {"y": x},
    }
    response = client.post("/vector_jacobian_product", json=vjp)
    assert response.status_code == 200, response.text

    bad = "def constraint(signals, dt):\n    pass\n"
    response = client.post("/apply", json={"inputs": {"x": x, "constraint": bad}})
    assert response.status_code == 422
    (error,) = response.json()["detail"]
    assert error["loc"] == ["body", "inputs", "constraint"]
    assert "takes parameter(s) ['dt'], which are not inputs" in error["msg"]
