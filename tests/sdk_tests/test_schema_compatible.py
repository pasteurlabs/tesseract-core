# Copyright 2025 Pasteur Labs. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

from typing import Annotated, Any, Literal

import pytest
from pydantic import BaseModel, ConfigDict, Field, PositiveFloat

from tesseract_core import Tesseract
from tesseract_core.runtime import Array, Float32, Float64, Int32
from tesseract_core.sdk import schema_tree


def _provided(model: type[BaseModel]) -> schema_tree.SchemaNode:
    return schema_tree.parse(model.model_json_schema(mode="serialization"))


def _expected(model: type[BaseModel]) -> schema_tree.SchemaNode:
    return schema_tree.parse(model.model_json_schema(mode="validation"))


def _check(provided: type[BaseModel], expected: type[BaseModel]):
    return schema_tree.compatible(_provided(provided), _expected(expected))


class Normal(BaseModel):
    kind: Literal["normal"]
    mean: float
    std: PositiveFloat


class Uniform(BaseModel):
    kind: Literal["uniform"]
    low: float
    high: float


Distribution = Annotated[Normal | Uniform, Field(discriminator="kind")]


class Distributions(BaseModel):
    params: dict[str, Distribution]


class Normals(BaseModel):
    params: dict[str, Normal]


class Ints(BaseModel):
    count: int
    tup: tuple[int, int]
    mode: Literal["a", "b"]


class Floats(BaseModel):
    count: float
    tup: list[float]
    mode: str


class Bounded(BaseModel):
    count: Annotated[int, Field(ge=1)]
    tup: tuple[int, int]
    mode: Literal["a", "b", "c"]


class Vec(BaseModel):
    x: Array[(None, 3), Float32]


class FixedVec(BaseModel):
    x: Array[(5, 3), Float64]


class BroadcastVec(BaseModel):
    x: Array[(5, 1), Float64]


class IntVec(BaseModel):
    x: Array[(None, 3), Int32]


class Loose(BaseModel):
    x: Any


class Optional_(BaseModel):
    x: Array[(None, 3), Float32] | None = None


class Extra(BaseModel):
    x: Array[(None, 3), Float32]
    y: int


class ClosedVec(Vec):
    # Like a Tesseract's InputSchema, which rejects keys it doesn't declare
    model_config = ConfigDict(extra="forbid")


# (provided, expected): every value of provided is valid under expected
COMPATIBLE = [
    (Normals, Distributions),
    (Ints, Floats),
    (Bounded, Floats),
    (FixedVec, Vec),
    (BroadcastVec, FixedVec),
    (IntVec, Vec),
    (Vec, Loose),
    # A model that ignores unknown keys accepts extra ones
    (Extra, Vec),
]

# (provided, expected, paths of the issues)
INCOMPATIBLE = [
    (Distributions, Normals, {"params.{*}.kind"}),
    (Floats, Ints, {"count", "tup.[0]", "tup.[1]", "tup", "mode"}),
    (Ints, Bounded, {"count"}),
    (Vec, FixedVec, {"x"}),
    (Vec, IntVec, {"x"}),
    (Optional_, Vec, {"x"}),
    # Extra keys aren't forbidden by Extra, so any of them could be sent
    (Extra, ClosedVec, {"y", "{*}"}),
    (Vec, Extra, {"y"}),
]


@pytest.mark.parametrize("provided, expected", COMPATIBLE)
def test_compatible_pairs(provided, expected):
    result = _check(provided, expected)
    assert result.verdict == "compatible", str(result)
    # An example of what is provided is indeed accepted
    expected.model_validate(schema_tree._example(_provided(provided)))


@pytest.mark.parametrize("provided, expected, paths", INCOMPATIBLE)
def test_incompatible_pairs_say_where(provided, expected, paths):
    result = _check(provided, expected)
    assert result.verdict == "incompatible"
    assert {issue.path for issue in result.issues} == paths


def test_a_different_variant_is_reported_by_its_tag_only():
    result = _check(Distributions, Normals)
    assert [str(issue) for issue in result.issues] == [
        'params.{*}.kind: expected one of "normal", got "uniform"'
    ]


def test_undecidable_is_unknown_not_incompatible():
    class Pattern(BaseModel):
        x: Annotated[str, Field(pattern="^a")]

    class OtherPattern(BaseModel):
        x: Annotated[str, Field(pattern="^b")]

    assert _check(Loose, Vec).verdict == "unknown"
    assert _check(OtherPattern, Pattern).verdict == "unknown"


def test_unsupported_schemas_are_unknown():
    class Tree(BaseModel):
        children: list["Tree"]

    assert _check(Tree, Tree).verdict == "unknown"


def test_compatible_across_tesseracts(tmp_path):
    """One Tesseract's outputs against another's inputs, from their OpenAPI schemas."""
    producer = tmp_path / "producer.py"
    producer.write_text(
        "from pydantic import BaseModel\n"
        "from tesseract_core.runtime import Array, Float64\n"
        "class InputSchema(BaseModel):\n"
        "    n: int\n"
        "class OutputSchema(BaseModel):\n"
        "    samples: Array[(None, 2), Float64]\n"
        "    names: list[str]\n"
        "def apply(inputs): ...\n"
    )
    consumer = tmp_path / "consumer.py"
    consumer.write_text(
        "from pydantic import BaseModel\n"
        "from tesseract_core.runtime import Array, Int64\n"
        "class InputSchema(BaseModel):\n"
        "    samples: Array[(None, 2), Int64]\n"
        "    names: list[str]\n"
        "class OutputSchema(BaseModel):\n"
        "    y: float\n"
        "def apply(inputs): ...\n"
    )
    outputs = schema_tree.parse(
        Tesseract.from_tesseract_api(producer).openapi_schema,
        "#/components/schemas/Apply_OutputSchema",
    )
    inputs = schema_tree.parse(
        Tesseract.from_tesseract_api(consumer).openapi_schema,
        "#/components/schemas/Apply_InputSchema",
    )
    # The runtime doesn't cast floats to integers
    result = schema_tree.compatible(outputs, inputs)
    assert result.verdict == "incompatible"
    assert [issue.path for issue in result.issues] == ["samples"]
