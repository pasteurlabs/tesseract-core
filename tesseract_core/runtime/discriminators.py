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


def require_discriminator_tags(schema: dict) -> dict:
    """Add the tag of each discriminated union to its members' ``required``, in place.

    A definition that is also used outside a discriminated union, or in unions
    with different tags, keeps its tag optional there: the union gets a copy of
    it with the tag required, named ``<name>_tagged`` (or ``<name>_tagged_<tag>``
    for each tag if there are several).

    Takes a JSON schema with ``$defs`` or an OpenAPI schema with
    ``components/schemas``. Returns the same schema.
    """
    definitions, prefix = _definitions(schema)
    unions = []
    used_elsewhere = set()

    def walk(node: Any, key: str | None = None) -> None:
        if isinstance(node, list):
            for item in node:
                walk(item)
        elif isinstance(node, dict):
            if key in _SCHEMA_MAPS:
                for value in node.values():
                    walk(value)
                return
            ref = node.get("$ref")
            if isinstance(ref, str) and ref.startswith(prefix):
                used_elsewhere.add(ref.removeprefix(prefix))
            is_union = _is_union(node)
            if is_union:
                unions.append(node)
            for k, value in node.items():
                if k in _DATA or k == "discriminator":
                    continue
                if k == "oneOf" and is_union:
                    # Members referenced by the union don't count as used elsewhere
                    walk([m for m in value if "$ref" not in m])
                else:
                    walk(value, k)

    walk(schema)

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
