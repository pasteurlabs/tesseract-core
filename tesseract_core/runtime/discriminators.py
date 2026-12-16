# Copyright 2025 Pasteur Labs. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Make the JSON schema of discriminated unions require their tags.

Pydantic rejects a member of a discriminated union that lacks its tag, even
when the tag field has a default, but the JSON schema it generates leaves a
defaulted tag out of ``required``. This fixes the generated schema, leaving
the models (and so validation) alone.
"""

import copy
from collections import defaultdict
from collections.abc import Iterator
from typing import Any

# Keys whose value maps names to schemas, rather than being a schema itself
_SCHEMA_MAPS = {"properties", "patternProperties", "$defs", "schemas"}
# Keys whose value is data, not schemas, so must not be searched for unions
_DATA = {"default", "examples", "example", "const", "enum"}


def _definitions(schema: dict) -> tuple[dict, str]:
    """The named definitions of a JSON or OpenAPI schema, and the prefix of refs to them."""
    if "components" in schema:
        return schema["components"].setdefault("schemas", {}), "#/components/schemas/"
    return schema.setdefault("$defs", {}), "#/$defs/"


def _is_union(node: dict) -> bool:
    return isinstance(node.get("discriminator"), dict) and isinstance(
        node.get("oneOf"), list
    )


def _schemas(node: Any, key: str | None = None) -> Iterator[tuple[dict, bool]]:
    """Every schema in `node`, each with whether it is a union's reference to a member.

    Skips data (defaults, examples, ...), and searches the values of maps from
    names to schemas, such as ``properties``, whatever their names.
    """
    if isinstance(node, list):
        for item in node:
            yield from _schemas(item)
    elif isinstance(node, dict):
        if key in _SCHEMA_MAPS:
            for value in node.values():
                yield from _schemas(value)
            return
        yield node, False
        for k, value in node.items():
            if k in _DATA or k == "discriminator":
                continue
            if k == "oneOf" and _is_union(node):
                for member in value:
                    if "$ref" in member:
                        yield member, True
                    else:
                        yield from _schemas(member)
            else:
                yield from _schemas(value, k)


def require_discriminator_tags(schema: dict) -> dict:
    """Return `schema` with the tag of each discriminated union required in its members.

    A definition that is also used outside a discriminated union, or in unions
    with different tags, keeps its tag optional there: the union gets a copy of
    it with the tag required, named ``<name>_tagged`` (or ``<name>_tagged_<tag>``
    for each tag if there are several).

    Takes a JSON schema with ``$defs`` or an OpenAPI schema with
    ``components/schemas``, and leaves it unchanged.
    """
    schema = copy.deepcopy(schema)
    definitions, prefix = _definitions(schema)
    nodes = list(_schemas(schema))
    unions = [node for node, is_member in nodes if not is_member and _is_union(node)]
    used_elsewhere = {
        node["$ref"].removeprefix(prefix)
        for node, is_member in nodes
        if not is_member and str(node.get("$ref", "")).startswith(prefix)
    }

    # Which tags each referenced definition needs, from the unions it is in
    tags = defaultdict(set)
    for union in unions:
        tag = union["discriminator"].get("propertyName")
        for member in union["oneOf"]:
            ref = member.get("$ref", "")
            if ref.startswith(prefix):
                tags[ref.removeprefix(prefix)].add(tag)
            else:
                _require(member, tag)

    # Point unions at tagged copies where the original must stay as it is
    copies = {}
    for name, needed in tags.items():
        if name not in used_elsewhere and len(needed) == 1:
            continue
        for tag in needed:
            suffix = "_tagged" if len(needed) == 1 else f"_tagged_{tag}"
            new_name = name + suffix
            while new_name in definitions:
                new_name += "_"
            copies[name, tag] = new_name
    for union in unions:
        tag = union["discriminator"].get("propertyName")
        for member in union["oneOf"]:
            name = member.get("$ref", "").removeprefix(prefix)
            if (name, tag) in copies:
                member["$ref"] = prefix + copies[name, tag]
        mapping = union["discriminator"].get("mapping", {})
        for value, ref in mapping.items():
            name = ref.removeprefix(prefix)
            if (name, tag) in copies:
                mapping[value] = prefix + copies[name, tag]

    # Copied after repointing, so unions nested in a copy are repointed too
    for (name, tag), new_name in copies.items():
        if name in definitions:
            definitions[new_name] = _require(copy.deepcopy(definitions[name]), tag)
    copied = {name for name, _ in copies}
    for name, needed in tags.items():
        if name not in copied and name in definitions:
            (tag,) = needed
            _require(definitions[name], tag)
    return schema


def _require(definition: dict, tag: str) -> dict:
    """Add `tag` to the required fields of an object schema that has it."""
    if tag in definition.get("properties", {}):
        required = definition.setdefault("required", [])
        if tag not in required:
            required.insert(0, tag)
    return definition
