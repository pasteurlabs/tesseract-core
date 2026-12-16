# Copyright 2025 Pasteur Labs. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

import copy
import json
from typing import Annotated, Literal

import pytest
from pydantic import BaseModel, Discriminator, Field, Tag, TypeAdapter

from tesseract_core.runtime.discriminators import require_discriminator_tags
from tesseract_core.runtime.serve import create_rest_api


class Normal(BaseModel):
    kind: Literal["normal"] = "normal"
    mean: float


class Uniform(BaseModel):
    kind: Literal["uniform"] = "uniform"
    low: float


Dist = Annotated[Normal | Uniform, Field(discriminator="kind")]


def _schema(annotation) -> dict:
    return require_discriminator_tags(TypeAdapter(annotation).json_schema())


def _unions(node):
    if isinstance(node, dict):
        if "discriminator" in node and "oneOf" in node:
            yield node
        for value in node.values():
            yield from _unions(value)
    elif isinstance(node, list):
        for value in node:
            yield from _unions(value)


def _member_names(union):
    return [m["$ref"].rsplit("/", 1)[1] for m in union["oneOf"]]


class OnField(BaseModel):
    d: Normal | Uniform = Field(discriminator="kind")


@pytest.mark.parametrize(
    "annotation",
    [
        Dist,
        Annotated[Normal | Uniform, Discriminator("kind")],
        Dist | None,
        dict[str, Dist],
        list[Dist],
        OnField,
    ],
)
def test_union_members_require_their_tag(annotation):
    # Pydantic rejects a member without its tag, so the schema must require it
    schema = _schema(annotation)
    assert schema["$defs"]["Normal"]["required"] == ["kind", "mean"]
    assert schema["$defs"]["Uniform"]["required"] == ["kind", "low"]
    # Used only in the union, so fixed in place rather than copied
    assert set(schema["$defs"]) == {"Normal", "Uniform"}


class Mixed(BaseModel):
    d: Dist
    n: Normal


def test_a_model_used_outside_a_union_gets_a_tagged_copy():
    schema = _schema(Mixed)
    defs = schema["$defs"]
    # Outside the union, the tag stays optional, as in the model
    assert defs["Normal"]["required"] == ["mean"]
    assert schema["properties"]["n"] == {"$ref": "#/$defs/Normal"}
    # The union uses a copy that requires it
    assert defs["Normal_tagged"]["required"] == ["kind", "mean"]
    (union,) = _unions(schema)
    assert _member_names(union) == ["Normal_tagged", "Uniform"]
    assert union["discriminator"]["mapping"]["normal"] == "#/$defs/Normal_tagged"


class Shape(BaseModel):
    type: Literal["shape"] = "shape"
    kind: Literal["normal"] = "normal"


class Other(BaseModel):
    type: Literal["other"] = "other"


class OtherKind(BaseModel):
    kind: Literal["other"] = "other"


class TwoTags(BaseModel):
    by_kind: Annotated[Shape | OtherKind, Field(discriminator="kind")]
    by_type: Annotated[Shape | Other, Field(discriminator="type")]


def test_a_model_in_unions_with_different_tags_gets_a_copy_per_tag():
    schema = _schema(TwoTags)
    defs = schema["$defs"]
    assert "required" not in defs["Shape"]
    assert defs["Shape_tagged_kind"]["required"] == ["kind"]
    assert defs["Shape_tagged_type"]["required"] == ["type"]
    by_kind, by_type = (
        schema["properties"]["by_kind"],
        schema["properties"]["by_type"],
    )
    assert _member_names(by_kind) == ["Shape_tagged_kind", "OtherKind"]
    assert _member_names(by_type) == ["Shape_tagged_type", "Other"]


def _tag_of(value):
    return value.get("kind") if isinstance(value, dict) else value.kind


def test_a_callable_discriminator_leaves_the_schema_alone():
    annotation = Annotated[
        Annotated[Normal, Tag("normal")] | Annotated[Uniform, Tag("uniform")],
        Discriminator(_tag_of),
    ]
    before = TypeAdapter(annotation).json_schema()
    assert require_discriminator_tags(copy.deepcopy(before)) == before


class Named(BaseModel):
    # Fields named like JSON schema keywords are still searched for unions
    default: Dist
    discriminator: Dist = Field(
        # A default that looks like a union is data, not a schema
        default_factory=lambda: Normal(mean=0),
        json_schema_extra={"examples": [{"oneOf": [], "discriminator": {}}]},
    )


def test_property_names_and_data_are_told_apart_from_schemas():
    schema = _schema(Named)
    assert schema["$defs"]["Normal"]["required"] == ["kind", "mean"]
    properties = schema["properties"]
    assert _member_names(properties["default"]) == ["Normal", "Uniform"]
    assert _member_names(properties["discriminator"]) == ["Normal", "Uniform"]
    assert properties["discriminator"]["examples"] == [
        {"oneOf": [], "discriminator": {}}
    ]


def test_an_existing_definition_with_the_copys_name_is_kept():
    class Normal_tagged(BaseModel):
        other: int

    class Clash(BaseModel):
        d: Dist
        n: Normal
        clash: Normal_tagged

    defs = _schema(Clash)["$defs"]
    assert defs["Normal_tagged"]["required"] == ["other"]
    assert defs["Normal_tagged_"]["required"] == ["kind", "mean"]


class Outer(BaseModel):
    kind: Literal["outer"] = "outer"
    inner: Dist


class Nested(BaseModel):
    d: Annotated[Outer | Uniform, Field(discriminator="kind")]
    o: Outer


def test_unions_inside_a_copied_model_are_fixed_too():
    schema = _schema(Nested)
    defs = schema["$defs"]
    assert defs["Outer_tagged"]["required"] == ["kind", "inner"]
    for outer in ("Outer", "Outer_tagged"):
        inner = defs[outer]["properties"]["inner"]
        assert _member_names(inner) == ["Normal", "Uniform"]
    assert defs["Normal"]["required"] == ["kind", "mean"]


def test_inline_members_require_their_tag():
    schema = {
        "oneOf": [{"properties": {"kind": {"const": "a"}}}],
        "discriminator": {"propertyName": "kind"},
    }
    assert require_discriminator_tags(schema)["oneOf"][0]["required"] == ["kind"]


def test_the_given_schema_is_left_unchanged():
    before = TypeAdapter(Mixed).json_schema()
    given = copy.deepcopy(before)
    require_discriminator_tags(given)
    assert given == before


def test_fixing_twice_changes_nothing():
    once = _schema(Mixed)
    assert require_discriminator_tags(copy.deepcopy(once)) == once


def test_the_served_openapi_schema_requires_tags(tmp_path, monkeypatch):
    from tesseract_core.runtime.core import load_module_from_path

    (tmp_path / "tesseract_api.py").write_text(
        "from typing import Annotated, Literal\n"
        "from pydantic import BaseModel, Field\n"
        "class Normal(BaseModel):\n"
        "    kind: Literal['normal'] = 'normal'\n"
        "    mean: float\n"
        "class Uniform(BaseModel):\n"
        "    kind: Literal['uniform'] = 'uniform'\n"
        "    low: float\n"
        "Dist = Annotated[Normal | Uniform, Field(discriminator='kind')]\n"
        "class InputSchema(BaseModel):\n"
        "    d: dict[str, Dist]\n"
        "class OutputSchema(BaseModel):\n"
        "    d: Dist\n"
        "def apply(inputs):\n"
        "    return {'d': {'kind': 'normal', 'mean': 0.0}}\n"
    )
    module = load_module_from_path(tmp_path / "tesseract_api.py")
    schema = create_rest_api(module).openapi()
    defs = schema["components"]["schemas"]
    for name in ("Apply_Normal", "Apply_Uniform"):
        assert defs[name]["required"][0] == "kind", json.dumps(defs[name])
