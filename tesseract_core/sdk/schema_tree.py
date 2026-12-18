# Copyright 2025 Pasteur Labs. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""A typed view of the JSON Schema a Tesseract publishes for its endpoints.

Clients only receive a Tesseract's OpenAPI schema, not the pydantic models it
was generated from. :func:`parse` turns that schema into a tree of
plain dataclasses, one per kind of type pydantic emits, so client code can ask
where a payload's arrays are and what shape and dtype they should have without
re-implementing JSON Schema traversal. :func:`map` maps a function
over a payload's leaves alongside that tree, :func:`iter_nodes` lists its
nodes, and :func:`fold` builds a value from it bottom-up.

Every node keeps the (resolved) JSON Schema it was parsed from as ``schema``,
for constraints that aren't modelled here, such as ``minimum`` or
``examples``.
"""

from __future__ import annotations

import base64
import json
import re
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import partial
from typing import Any, Literal, TypeVar

import numpy as np

__all__ = [
    "AnySchema",
    "ArraySchema",
    "Compatibility",
    "Issue",
    "LiteralSchema",
    "ObjectSchema",
    "ScalarSchema",
    "SchemaNode",
    "SequenceSchema",
    "UnionSchema",
    "UnsupportedSchema",
    "compatible",
    "fold",
    "iter_nodes",
    "map",
    "map_with_path",
    "parse",
]

ScalarType = Literal["string", "number", "integer", "boolean", "null"]


@dataclass(frozen=True)
class SchemaNode:
    """Base class of the nodes :func:`parse` returns.

    Each subclass says which schemas it describes (``_matches``) and how to
    build itself from one (``_from_schema``). :func:`parse` tries them
    in the order of ``_NODE_TYPES``.
    """

    schema: Mapping = field(
        default_factory=dict, repr=False, compare=False, kw_only=True
    )

    @classmethod
    def _matches(cls, schema: Mapping) -> bool:
        """Whether ``schema`` (with any ``$ref`` resolved) is of this kind."""
        raise NotImplementedError

    @classmethod
    def _from_schema(cls, schema: Mapping, parser: _SchemaParser) -> SchemaNode:
        """Build the node for ``schema``, using ``parser`` for its sub-schemas."""
        raise NotImplementedError

    def _accepts(self, value: Any) -> bool:
        """Whether ``value`` could be meant for this node as it is, judged by its top level.

        Used to pick a union's member. Only checks what is cheap to check
        without descending into ``value``, so unlike
        :meth:`_check_compatibility` it is not a full check. Judged as the
        server sees ``value`` once the SDK has encoded it: arrays (numpy
        scalars included) as arrays, everything else as JSON.
        """
        raise NotImplementedError

    def _check_compatibility(self, provided: Any, path: str) -> list[Issue]:
        """The issues with passing values of ``provided``, a node of the same kind, here.

        Compares two schemas, where :meth:`_accepts` looks at a single value.
        Used by :func:`compatible`, which handles pairs of different kinds and
        compares children by calling itself.
        """
        raise NotImplementedError

    def _converts(self, value: Any) -> bool:
        """Whether the server would convert ``value`` to this node, like a number to an array.

        A member that :meth:`_accepts` ``value`` as it is wins over one that
        only converts it, as in pydantic's unions.
        """
        return False

    def _children(self) -> dict[Any, SchemaNode]:
        """The nodes directly below this one, by property name or position.

        ``...`` stands for any other key or item (``additionalProperties`` or
        ``items``).
        """
        return {}


@dataclass(frozen=True)
class ArraySchema(SchemaNode):
    """An ``Array[...]`` field.

    ``shape`` is ``None`` for an ``Array[..., ...]`` field, with ``None`` for
    each dimension of any size. ``dtype`` is ``None`` for a field that accepts
    any dtype.
    """

    shape: tuple[int | None, ...] | None
    dtype: str | None
    differentiable: bool

    @classmethod
    def _matches(cls, schema: Mapping) -> bool:
        return "array_flags" in schema

    @classmethod
    def _from_schema(cls, schema: Mapping, parser: _SchemaParser) -> ArraySchema:
        return cls(
            shape=_array_shape(schema),
            dtype=_array_dtype(schema),
            differentiable="DIFFERENTIABLE" in schema.get("array_flags", ()),
            schema=schema,
        )

    def _accepts(self, value: Any) -> bool:
        if not (hasattr(value, "shape") and hasattr(value, "dtype")):
            return False
        return self.shape is None or len(value.shape) == len(self.shape)

    def _converts(self, value: Any) -> bool:
        # A number is an array of shape (), and nested lists one of their depth
        if _is_json_scalar(value) and isinstance(value, (int, float)):
            return not self.shape
        if _is_sequence(value):
            return self.shape is None or _depth(value) == len(self.shape)
        return False

    def _check_compatibility(self, provided: ArraySchema, path: str) -> list[Issue]:
        issues = []
        if self.dtype is not None:
            # An open field can hold any dtype it accepts
            offered = (
                _accepted_dtypes(provided.schema)
                if provided.dtype is None
                else frozenset([provided.dtype])
            )
            accepted = _accepted_dtypes(self.schema)
            if offered is None or accepted is None:
                if offered != {self.dtype}:
                    issues.append(
                        Issue(
                            path,
                            "unknown",
                            f"can't tell whether dtype {self.dtype} is met",
                        )
                    )
            elif not offered <= accepted:
                issues.append(
                    Issue(
                        path,
                        "incompatible",
                        f"expected dtype {self.dtype}, got "
                        f"{provided.dtype or 'any dtype'}, which can't be cast to it",
                    )
                )
        if self.shape is None:
            return issues
        if provided.shape is None:
            issues.append(
                Issue(
                    path, "incompatible", f"expected shape {self.shape}, got any shape"
                )
            )
        elif len(provided.shape) != len(self.shape):
            issues.append(
                Issue(
                    path,
                    "incompatible",
                    f"expected shape {self.shape}, got shape {provided.shape}",
                )
            )
        else:
            for i, (have, want) in enumerate(
                zip(provided.shape, _shape_dims(self.schema), strict=False)
            ):
                if want is not None and (have is None or have not in want):
                    issues.append(
                        Issue(
                            path,
                            "incompatible",
                            f"expected shape {self.shape}, got shape {provided.shape}"
                            f" (dimension {i})",
                        )
                    )
        return issues


def _array_shape(schema: Mapping) -> tuple[int | None, ...] | None:
    shape_schema = schema.get("properties", {}).get("shape", {})
    if "items" in shape_schema:  # Array[..., dtype]
        return None
    dims = []
    for dim in shape_schema.get("prefixItems", ()):
        if "const" in dim:
            dims.append(dim["const"])
        elif "enum" in dim:  # [1, N]: N, or 1 to broadcast to it
            dims.append(max(dim["enum"]))
        else:
            dims.append(None)
    return tuple(dims)


def _depth(value: Any) -> int:
    """How deeply lists nest at the start of ``value``, the rank of the array it makes."""
    depth = 0
    while _is_sequence(value):
        depth += 1
        if not value:
            break
        value = value[0]
    return depth


def _array_dtype(schema: Mapping) -> str | None:
    """The dtype an array field declares, or ``None`` if it accepts any.

    Read from ``array_dtype`` where the schema has it (tesseract-core#898,
    in 1.16). Tesseracts built with older versions only carry the dtype in
    the ``dtype`` property's ``examples``, with ``float64`` there for an open field too; an open field
    also accepts complex input, which a ``Float64`` field does not.
    """
    if "array_dtype" in schema:
        return schema["array_dtype"]
    dtype_schema = schema.get("properties", {}).get("dtype", {})
    name = (dtype_schema.get("examples") or [None])[0]
    if name == "float64" and "complex128" in dtype_schema.get("enum", ()):
        return None
    return name


@dataclass(frozen=True)
class LiteralSchema(SchemaNode):
    """A ``const`` or ``enum``: one of a fixed set of values."""

    values: tuple

    @classmethod
    def _matches(cls, schema: Mapping) -> bool:
        return "const" in schema or "enum" in schema

    @classmethod
    def _from_schema(cls, schema: Mapping, parser: _SchemaParser) -> LiteralSchema:
        values = (schema["const"],) if "const" in schema else tuple(schema["enum"])
        return cls(values, schema=schema)

    def _accepts(self, value: Any) -> bool:
        # Literals are JSON values; anything else (an array) can't be one,
        # and comparing an array or tracer with `in` isn't safe anyway
        return _is_json_scalar(value) and value in self.values

    def _check_compatibility(self, provided: LiteralSchema, path: str) -> list[Issue]:
        rejected = [
            v
            for v in provided.values
            if not any(_same_value(v, w) for w in self.values)
        ]
        if not rejected:
            return []
        got = ", ".join(json.dumps(v) for v in rejected)
        return [Issue(path, "incompatible", f"expected {_describe(self)}, got {got}")]


@dataclass(frozen=True)
class UnionSchema(SchemaNode):
    """``anyOf``, ``oneOf`` or a list of types: a value matching any of ``members``.

    ``tags`` holds, for each member, the properties a value must set to be
    that member: the ``discriminator`` of the unions it came from.
    """

    members: tuple[SchemaNode, ...]
    tags: tuple[frozenset[str], ...] = field(
        default=(), repr=False, compare=False, kw_only=True
    )

    @classmethod
    def _matches(cls, schema: Mapping) -> bool:
        return (
            "anyOf" in schema
            or "oneOf" in schema
            or isinstance(schema.get("type"), list)
            or schema.get("nullable") is True  # OpenAPI 3.0
        )

    @classmethod
    def _from_schema(cls, schema: Mapping, parser: _SchemaParser) -> UnionSchema:
        base = {k: v for k, v in schema.items() if k != "nullable"}
        alternatives = [*base.get("anyOf", ()), *base.get("oneOf", ())]
        if not alternatives and isinstance(base.get("type"), list):
            alternatives = [{**base, "type": t} for t in base["type"]]
        if not alternatives:  # only nullable
            alternatives = [base]
        if schema.get("nullable") is True:
            alternatives.append({"type": "null"})
        discriminator = schema.get("discriminator", {}).get("propertyName")
        own = frozenset() if discriminator is None else frozenset({discriminator})
        members, tags = [], []
        for alternative in alternatives:
            node = parser.parse(alternative)
            # Flatten nested unions, such as an optional discriminated union
            if isinstance(node, UnionSchema):
                members.extend(node.members)
                tags.extend(own | t for t in node._member_tags())
            else:
                members.append(node)
                tags.append(own)
        return cls(tuple(members), tags=tuple(tags), schema=schema)

    def _member_tags(self) -> tuple[frozenset[str], ...]:
        return self.tags or (frozenset(),) * len(self.members)

    def _children(self) -> dict[Any, SchemaNode]:
        return dict(enumerate(self.members))


@dataclass(frozen=True)
class ObjectSchema(SchemaNode):
    """A model (``properties``), a dict (``additionalProperties``) or both.

    ``additional`` is the schema of keys not in ``properties``, or ``None`` if
    no other keys are allowed.
    """

    properties: Mapping[str, SchemaNode]
    required: frozenset[str]
    additional: SchemaNode | None

    @classmethod
    def _matches(cls, schema: Mapping) -> bool:
        return (
            schema.get("type") == "object"
            or "properties" in schema
            or "additionalProperties" in schema
        )

    @classmethod
    def _from_schema(cls, schema: Mapping, parser: _SchemaParser) -> ObjectSchema:
        additional = schema.get("additionalProperties", True)
        return cls(
            properties={
                k: parser.parse(v) for k, v in schema.get("properties", {}).items()
            },
            required=frozenset(schema.get("required", ())),
            additional=None if additional is False else parser.parse(additional),
            schema=schema,
        )

    def _accepts(self, value: Any) -> bool:
        if not isinstance(value, Mapping) or not self.required <= value.keys():
            return False
        if self.additional is None and not value.keys() <= self.properties.keys():
            return False
        # A tag (Literal field) the value sets must be one this model allows
        return all(
            prop._accepts(value[key])
            for key, prop in self.properties.items()
            if isinstance(prop, LiteralSchema) and key in value
        )

    def _check_compatibility(self, provided: ObjectSchema, path: str) -> list[Issue]:
        issues = []
        extra = provided.additional
        for key, want in self.properties.items():
            sub = _join(path, key)
            if key in provided.properties:
                if key in self.required and key not in provided.required:
                    issues.append(
                        Issue(sub, "incompatible", "required, but may be missing")
                    )
                issues += _compare(provided.properties[key], want, sub)
            elif key in self.required:
                issues.append(Issue(sub, "incompatible", "required, but not provided"))
            elif extra is not None:
                issues += _compare(extra, want, sub)
        for key, have in provided.properties.items():
            if key in self.properties:
                continue
            sub = _join(path, key)
            if self.additional is None:
                issues.append(Issue(sub, "incompatible", "provided, but not accepted"))
            else:
                issues += _compare(have, self.additional, sub)
        if extra is not None:
            sub = _join(path, "{*}")
            if self.additional is None:
                issues.append(
                    Issue(
                        sub,
                        "incompatible",
                        "may have keys other than "
                        f"{sorted(self.properties)}, which aren't accepted",
                    )
                )
            else:
                issues += _compare(extra, self.additional, sub)
        return issues

    def _children(self) -> dict[Any, SchemaNode]:
        extra = {} if self.additional is None else {...: self.additional}
        return {**self.properties, **extra}


@dataclass(frozen=True)
class SequenceSchema(SchemaNode):
    """A list (``items``), or a tuple or NamedTuple (``prefixItems``).

    ``prefix`` holds the schemas of the leading positional items, and
    ``items`` that of any item after them, or ``None`` if there can't be any.
    """

    prefix: tuple[SchemaNode, ...]
    items: SchemaNode | None

    @classmethod
    def _matches(cls, schema: Mapping) -> bool:
        return (
            schema.get("type") == "array"
            or "items" in schema
            or "prefixItems" in schema
        )

    @classmethod
    def _from_schema(cls, schema: Mapping, parser: _SchemaParser) -> SequenceSchema:
        prefix = tuple(parser.parse(m) for m in schema.get("prefixItems", ()))
        items = schema.get("items", True)
        max_items = schema.get("maxItems")
        # pydantic closes a tuple with maxItems rather than items: false
        closed = items is False or (max_items is not None and max_items <= len(prefix))
        return cls(
            prefix=prefix,
            items=None if closed else parser.parse(items),
            schema=schema,
        )

    def _accepts(self, value: Any) -> bool:
        if not _is_sequence(value) or len(value) < self.schema.get("minItems", 0):
            return False
        return self.items is not None or len(value) <= len(self.prefix)

    def _check_compatibility(self, provided: SequenceSchema, path: str) -> list[Issue]:
        issues = []
        for i in range(max(len(provided.prefix), len(self.prefix))):
            have = provided.prefix[i] if i < len(provided.prefix) else provided.items
            want = self.prefix[i] if i < len(self.prefix) else self.items
            if have is None or want is None:
                break
            issues += _compare(have, want, _join(path, f"[{i}]"))
        if provided.items is not None and self.items is not None:
            issues += _compare(provided.items, self.items, _join(path, "[*]"))
        provided_max = provided.schema.get(
            "maxItems", len(provided.prefix) if provided.items is None else None
        )
        expected_max = self.schema.get(
            "maxItems", len(self.prefix) if self.items is None else None
        )
        return issues + _compare_lengths(
            provided.schema,
            {**self.schema, "maxItems": expected_max}
            if expected_max is not None
            else self.schema,
            path,
            "array",
            provided_max,
        )

    def _children(self) -> dict[Any, SchemaNode]:
        extra = {} if self.items is None else {...: self.items}
        return {**dict(enumerate(self.prefix)), **extra}


@dataclass(frozen=True)
class ScalarSchema(SchemaNode):
    """A JSON scalar: string, number, integer, boolean or null."""

    type: ScalarType

    @classmethod
    def _matches(cls, schema: Mapping) -> bool:
        return schema.get("type") in ("string", "number", "integer", "boolean", "null")

    @classmethod
    def _from_schema(cls, schema: Mapping, parser: _SchemaParser) -> ScalarSchema:
        return cls(schema["type"], schema=schema)

    def _accepts(self, value: Any) -> bool:
        if not _is_json_scalar(value):
            return False
        if isinstance(value, bool):  # bool is an int subclass, but not a JSON number
            return self.type == "boolean"
        return isinstance(value, _SCALAR_PYTHON_TYPES[self.type])

    def _check_compatibility(self, provided: ScalarSchema, path: str) -> list[Issue]:
        widening = self.type == "number" and provided.type == "integer"
        if provided.type != self.type and not widening:
            return [
                Issue(
                    path,
                    "incompatible",
                    f"expected {_describe(self)}, got {_describe(provided)}",
                )
            ]
        issues = []
        if self.type in ("number", "integer"):
            issues += _compare_bounds(provided.schema, self.schema, path, "a number")
            step = self.schema.get("multipleOf")
            if step is not None:
                have = provided.schema.get("multipleOf")
                if have is None:
                    issues.append(
                        Issue(path, "incompatible", f"expected a multiple of {step}")
                    )
                elif not (have / step).is_integer():
                    issues.append(
                        Issue(
                            path,
                            "unknown",
                            f"can't tell whether {have} is a multiple of {step}",
                        )
                    )
        if self.type == "string":
            issues += _compare_lengths(
                provided.schema,
                self.schema,
                path,
                "string",
                provided.schema.get("maxLength"),
            )
            for keyword in ("pattern", "format"):
                want = self.schema.get(keyword)
                if want is not None and provided.schema.get(keyword) != want:
                    issues.append(
                        Issue(
                            path,
                            "unknown",
                            f"can't tell whether {keyword} {want!r} is met",
                        )
                    )
        return issues

    def _check_value_compatibility(self, value: Any, path: str) -> list[Issue]:
        """The issues with passing the literal ``value`` here."""
        if not self._accepts(value):
            return [
                Issue(
                    path,
                    "incompatible",
                    f"expected {_describe(self)}, got {json.dumps(value)}",
                )
            ]
        return _value_issues(self.schema, value, path)


@dataclass(frozen=True)
class AnySchema(SchemaNode):
    """A schema without constraints, such as ``Any`` or a bare ``{}``."""

    @classmethod
    def _matches(cls, schema: Mapping) -> bool:
        """Anything: the fallback when no other node type matches."""
        return True

    @classmethod
    def _from_schema(cls, schema: Mapping, parser: _SchemaParser) -> AnySchema:
        return cls(schema=schema)

    def _accepts(self, value: Any) -> bool:
        return True


@dataclass(frozen=True)
class UnsupportedSchema(AnySchema):
    """A schema the parser can't handle, such as a recursive definition.

    It is treated like :class:`AnySchema`, so arrays under it aren't found.
    ``reason`` says what wasn't supported. Find these nodes with
    :func:`iter_nodes` to decide whether to raise, warn or carry on.
    """

    reason: str


# In priority order: an array's schema is also an object's, a Literal's has a
# scalar type too, and AnySchema takes whatever is left.
_NODE_TYPES: tuple[type[SchemaNode], ...] = (
    ArraySchema,
    LiteralSchema,
    UnionSchema,
    ObjectSchema,
    SequenceSchema,
    ScalarSchema,
    AnySchema,
)


def parse(document: Any, pointer: str = "#") -> SchemaNode:
    """Parse the JSON Schema at ``pointer`` in ``document`` into a :class:`SchemaNode` tree.

    Args:
        document: A JSON Schema, or a document that contains one, such as a
            Tesseract's OpenAPI schema (``Tesseract.openapi_schema``). Each
            ``$ref`` is followed as a JSON Pointer from the root of
            ``document``, so definitions can live under ``$defs``,
            ``definitions``, ``components/schemas`` or anywhere else in it.
        pointer: Where the schema to parse is in ``document``, written like a
            ``$ref``, for example ``"#/components/schemas/Apply_InputSchema"``.
            Defaults to ``"#"``, the whole document.

    Raises:
        ValueError: If ``pointer`` doesn't point into ``document``.
    """
    try:
        _resolve_pointer(document, pointer)
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        raise ValueError(f"{pointer!r} does not point into the document") from exc
    # Parsed like any other $ref, so a schema that refers back to itself is caught
    return _SchemaParser(document).parse({"$ref": pointer})


class _SchemaParser:
    """Parses the schemas in ``document``, following each ``$ref`` into it.

    Each ``$ref`` is parsed once, and its node is reused wherever it appears.
    ``_expanding`` holds the ``$ref`` pointers being parsed on the way to the
    current schema, to catch one that contains itself.
    """

    def __init__(self, document: Any) -> None:
        self.document = document
        self._expanding: set[str] = set()
        self._parsed: dict[str, SchemaNode] = {}

    def parse(self, schema: Any) -> SchemaNode:
        """Parse ``schema`` into the first node type in ``_NODE_TYPES`` that matches it."""
        # `True` allows anything. `False` (nothing allowed) is handled by the
        # callers, where pydantic emits it: additionalProperties and items.
        if not isinstance(schema, Mapping):
            return AnySchema()

        if "$ref" in schema:
            node = self._parse_ref(schema["$ref"], schema)
            return _with_siblings(node, schema, "$ref")

        all_of = schema.get("allOf", ())
        if len(all_of) > 1:
            return _unsupported(f"'allOf' with {len(all_of)} members", schema)
        if all_of:
            return _with_siblings(self.parse(all_of[0]), schema, "allOf")

        node_type = next(t for t in _NODE_TYPES if t._matches(schema))
        return node_type._from_schema(schema, self)

    def _parse_ref(self, pointer: str, schema: Mapping) -> SchemaNode:
        if pointer in self._parsed:
            return self._parsed[pointer]
        if pointer in self._expanding:
            return _unsupported(f"recursive $ref {pointer!r}", schema)
        try:
            target = _resolve_pointer(self.document, pointer)
        except (KeyError, IndexError, TypeError, ValueError):
            return _unsupported(
                f"$ref {pointer!r}, which doesn't point into the document", schema
            )
        self._expanding.add(pointer)
        try:
            node = self.parse(target)
        finally:
            self._expanding.remove(pointer)
        # A $ref on a cycle is cached with the cycle cut where it was first
        # reached; any other way into it is the same cycle, cut elsewhere.
        self._parsed[pointer] = node
        return node


def _with_siblings(node: SchemaNode, schema: Mapping, keyword: str) -> SchemaNode:
    """``node`` with the keys next to ``keyword`` in ``schema`` added to its ``schema``.

    Such as the ``description`` pydantic writes next to a field's ``$ref``,
    which says what this use of the definition is for, so it takes precedence
    over the definition's own.
    """
    siblings = {k: v for k, v in schema.items() if k != keyword}
    if not siblings:
        return node
    return replace(node, schema={**node.schema, **siblings})


def _resolve_pointer(document: Any, pointer: str) -> Any:
    """Follow a JSON Pointer within ``document``, such as ``"#/$defs/Name"``."""
    if pointer != "#" and not pointer.startswith("#/"):
        raise ValueError(
            f"only pointers within the document are supported: {pointer!r}"
        )
    node = document
    for token in pointer.split("/")[1:]:
        token = token.replace("~1", "/").replace("~0", "~")
        node = node[int(token)] if isinstance(node, list) else node[token]
    return node


def _unsupported(construct: str, schema: Mapping) -> UnsupportedSchema:
    return UnsupportedSchema(f"cannot parse the {construct}", schema=schema)


def map(
    func: Callable[[SchemaNode | None, Any], Any],
    schema: SchemaNode | None,
    tree: Any,
    is_leaf: Callable[[Any], bool] | None = None,
) -> Any:
    """Map ``func`` over the leaves of ``tree``, paired with their place in ``schema``.

    Like ``jax.tree.map`` with ``schema`` as the first tree, except that
    ``schema`` decides the structure: ``tree`` is walked alongside it, and each
    leaf is replaced by ``func(node, leaf)``. In a union, the value goes to
    the one member that accepts it.

    Args:
        func: Called as ``func(node, leaf)``, where ``node`` is the schema of
            the leaf's position: for example an :class:`ArraySchema` for an
            array field. It is ``None`` where the schema doesn't say, such as a
            key it doesn't declare or a union with no member that
            accepts the value. It is the schema of the leaf's position, not
            a promise that the leaf fits it: only a union's member is chosen
            by the value.
        schema: The parsed schema of ``tree``, from :func:`parse`.
        tree: A payload such as the inputs to :meth:`Tesseract.apply`: nested
            dicts, lists and tuples (NamedTuples included), with arrays and
            scalars as leaves. A leaf is any value the schema doesn't describe
            as a dict, list or tuple.
        is_leaf: If given, called on each value before it is walked into; a
            value for which it returns ``True`` is passed to ``func`` whole.

    Returns:
        ``tree`` with each leaf replaced, rebuilt with the same container types
        (dicts become plain dicts).
    """
    return map_with_path(partial(_drop_path, func), schema, tree, is_leaf)


def map_with_path(
    func: Callable[[str, SchemaNode | None, Any], Any],
    schema: SchemaNode | None,
    tree: Any,
    is_leaf: Callable[[Any], bool] | None = None,
) -> Any:
    """Like :func:`map`, but calls ``func(path, node, leaf)``.

    ``path`` locates the leaf in Tesseract's path format, the one
    ``vjp_inputs`` and ``differentiable_arrays`` use: model fields as they
    are, dict keys in braces and indices in brackets, as in
    ``"table.{k}.[0].x"``. The root of ``tree`` is ``""``.
    """
    return _map(func, schema, tree, is_leaf, "")


def _drop_path(func: Callable, path: str, node: SchemaNode | None, leaf: Any) -> Any:
    return func(node, leaf)


def _map(
    func: Callable[[str, SchemaNode | None, Any], Any],
    schema: SchemaNode | None,
    tree: Any,
    is_leaf: Callable[[Any], bool] | None,
    path: str,
) -> Any:
    if isinstance(schema, UnionSchema):
        schema = _pick_union_member(tree, schema)
    if is_leaf is not None and is_leaf(tree):
        return func(path, schema, tree)
    if isinstance(schema, ObjectSchema) and isinstance(tree, Mapping):
        return {
            key: _map(
                func,
                schema.properties.get(key, schema.additional),
                item,
                is_leaf,
                _join(path, _key_segment(schema, key)),
            )
            for key, item in tree.items()
        }
    if isinstance(schema, SequenceSchema) and _is_sequence(tree):
        out = [
            _map(
                func,
                schema.prefix[i] if i < len(schema.prefix) else schema.items,
                item,
                is_leaf,
                _join(path, f"[{i}]"),
            )
            for i, item in enumerate(tree)
        ]
        if hasattr(tree, "_fields"):  # NamedTuple
            return type(tree)(*out)
        return type(tree)(out)
    return func(path, schema, tree)


def _key_segment(schema: ObjectSchema, key: Any) -> str:
    """A model field as it is; a dict key (``additionalProperties``) in braces."""
    if key in schema.properties or schema.additional is None:
        return str(key)
    return "{" + _escape_dict_key(str(key)) + "}"


def _escape_dict_key(key: str) -> str:
    # Same as tesseract_core.runtime.tree_transforms.escape_dict_key. Not shared:
    # the runtime is an optional extra of the SDK, and the SDK isn't installed in
    # a built Tesseract, so neither can import the other.
    return "".join("\\" + c if c in "{}\\" else c for c in key)


def _join(path: str, segment: str) -> str:
    return f"{path}.{segment}" if path else segment


def iter_nodes(schema: SchemaNode) -> Iterator[SchemaNode]:
    """Yield ``schema`` and every node below it, parents before children.

    Similar to :func:`ast.walk`. A ``$ref`` used in several places is
    yielded once per use.
    """
    yield schema
    for child in schema._children().values():
        yield from iter_nodes(child)


Result = TypeVar("Result")


def fold(
    func: Callable[[SchemaNode, dict[Any, Result]], Result], schema: SchemaNode
) -> Result:
    """Build a value from ``schema`` bottom-up, one node at a time.

    For work on the schema alone, with no payload to walk (for that, see
    :func:`map`), such as generating an example payload or listing where the
    arrays are. ``fold`` does the recursion: ``func`` only says how to turn one
    node, plus the values already built for its children, into that node's
    value.

    Every child is built before its parent sees it, including union members
    ``func`` then ignores, and a ``$ref`` used in several places is built once
    per use.

    This is a tree fold, like Haskell's ``Data.Tree.foldTree``, rather than a
    list fold such as :func:`functools.reduce`. There is no initial value:
    ``func`` called on a node without children (``results`` empty) is the base
    case. For a flat total, such as counting arrays, ``functools.reduce`` over
    :func:`iter_nodes` is enough; ``fold`` is for results shaped by the tree.

    Args:
        func: Called as ``func(node, results)`` on every node, after it has
            been called on all of the node's children. ``results`` is a dict
            of what ``func`` returned for each child, keyed by where the child
            sits in ``node``:

            - :class:`ObjectSchema`: the property name for each of
              ``properties``, and ``...`` for ``additional``;
            - :class:`SequenceSchema`: the index for each of ``prefix``, and
              ``...`` for ``items``;
            - :class:`UnionSchema`: the index for each of ``members``.

            ``additional`` or ``items`` that is ``None`` has no entry, and
            every other kind of node has no children, so its ``results`` is
            empty.
        schema: The parsed schema, from :func:`parse`.

    Returns:
        What ``func`` returned for ``schema`` itself, so ``fold`` returns
        whatever type ``func`` does.

    Example:
        The deepest nesting in a schema, counting ``schema`` itself as 1::

            def depth(node, results):
                return 1 + max(results.values(), default=0)


            schema_tree.fold(depth, schema)
    """
    results = {k: fold(func, c) for k, c in schema._children().items()}
    return func(schema, results)


Verdict = Literal["compatible", "unknown", "incompatible"]

# Worst first, so that ``max`` over issues gives the overall verdict
_SEVERITY: dict[str, int] = {"compatible": 0, "unknown": 1, "incompatible": 2}


@dataclass(frozen=True)
class Issue:
    """One reason why a provided schema doesn't, or might not, fit an expected one.

    ``path`` locates the issue in the format of :func:`map_with_path`, with
    ``{*}`` for any dict key and ``[*]`` for any list item. ``verdict`` is
    ``"incompatible"`` if some value of the provided schema is certainly
    rejected there, and ``"unknown"`` if :func:`compatible` can't tell.
    """

    path: str
    verdict: Literal["unknown", "incompatible"]
    message: str

    def __str__(self) -> str:
        return f"{self.path or '<root>'}: {self.message}"


@dataclass(frozen=True)
class Compatibility:
    """The result of :func:`compatible`: a verdict, and the issues behind it."""

    issues: tuple[Issue, ...] = ()

    @property
    def verdict(self) -> Verdict:
        """``"compatible"`` without issues, else the worst verdict among them."""
        return max(
            (issue.verdict for issue in self.issues),
            key=_SEVERITY.__getitem__,
            default="compatible",
        )

    def __str__(self) -> str:
        return "\n".join([self.verdict, *(f"  {issue}" for issue in self.issues)])


def compatible(provided: SchemaNode, expected: SchemaNode) -> Compatibility:
    """Whether every value of the ``provided`` schema is valid under ``expected``.

    This is the check behind passing one Tesseract's output to another's
    input, or a reference to a Tesseract where a given signature is expected,
    when only their schemas are known. It answers with one of three verdicts:

    - ``"compatible"``: every value ``provided`` describes is valid under
      ``expected``.
    - ``"incompatible"``: some value ``provided`` describes is rejected, such
      as a float where an integer is expected, an array of any size where one
      of size 3 is expected, or a key ``expected`` doesn't allow.
    - ``"unknown"``: the schemas don't say enough to decide, for example
      where ``provided`` is ``Any``, where a schema couldn't be parsed, or
      where both have a ``pattern`` and they differ.

    Each verdict other than ``"compatible"`` comes with the :class:`Issue` s
    that led to it, located by path.

    Some JSON Schema keywords are compared: types, ``const`` and ``enum``,
    numeric bounds, string and list lengths, required and additional keys,
    and array shapes and dtypes, which follow the runtime's broadcasting and
    casting rules. Others, such as ``pattern`` and ``format``, only compare as
    equal or unknown, and the rest are ignored.

    Schemas are read as JSON Schema defines them. In particular, an object
    schema without ``additionalProperties`` allows any other keys, which is
    what pydantic emits for a model unless it forbids extra fields. A
    Tesseract's own endpoint schemas forbid them.

    Args:
        provided: The parsed schema of the values on offer, such as an
            endpoint's outputs, from :func:`parse`.
        expected: The parsed schema of what is accepted, such as an
            endpoint's inputs.

    Example:
        Whether ``a``'s outputs can be passed as ``b``'s inputs::

            outputs = schema_tree.parse(
                a.openapi_schema, "#/components/schemas/Apply_OutputSchema"
            )
            inputs = schema_tree.parse(
                b.openapi_schema, "#/components/schemas/Apply_InputSchema"
            )
            result = schema_tree.compatible(outputs, inputs)
            if result.verdict == "incompatible":
                raise ValueError(str(result))
    """
    return Compatibility(tuple(_compare(provided, expected, "")))


def _compare(provided: SchemaNode, expected: SchemaNode, path: str) -> list[Issue]:
    """The issues with passing values of ``provided`` where ``expected`` is accepted.

    Rules that involve two kinds of node, or unions, are here, in order.
    Pairs of the same kind go to the expected node's ``_check_compatibility``.
    """
    for node in (provided, expected):
        if isinstance(node, UnsupportedSchema):
            return [Issue(path, "unknown", node.reason)]
    if type(expected) is AnySchema:
        return []
    if isinstance(provided, UnionSchema):
        # Every alternative on offer has to be accepted
        return [i for m in provided.members for i in _compare(m, expected, path)]
    if isinstance(expected, UnionSchema):
        return _compare_to_union(provided, expected, path)
    if type(provided) is AnySchema:
        return [
            Issue(path, "unknown", "the provided schema doesn't say what the value is")
        ]
    if _tags_disjoint(provided, expected):
        # A different variant: the tag says it all, the other fields are noise
        return [
            issue
            for key, tag in expected.properties.items()
            if isinstance(tag, LiteralSchema)
            and isinstance(provided.properties.get(key), LiteralSchema)
            for issue in tag._check_compatibility(
                provided.properties[key], _join(path, key)
            )
        ]
    if type(provided) is type(expected):
        return expected._check_compatibility(provided, path)
    if isinstance(provided, LiteralSchema) and isinstance(expected, ScalarSchema):
        return [
            issue
            for value in provided.values
            for issue in expected._check_value_compatibility(value, path)
        ]
    if isinstance(expected, ArraySchema) and _may_convert_to_array(provided):
        # The runtime may turn a number or nested list into an array; whether it
        # fits the shape and dtype depends on the value
        return [
            Issue(
                path,
                "unknown",
                f"expected {_describe(expected)}, got {_describe(provided)}, "
                "which only some values can be converted from",
            )
        ]
    return [
        Issue(
            path,
            "incompatible",
            f"expected {_describe(expected)}, got {_describe(provided)}",
        )
    ]


def _compare_to_union(
    provided: SchemaNode, expected: UnionSchema, path: str
) -> list[Issue]:
    """Accepted if one member accepts all of ``provided``.

    That is stricter than JSON Schema, where different values could each go
    to a different member, but it is how discriminated unions are used.
    """
    # Members whose tag can't match provided's are left out, so the issues
    # reported are those of the member a tagged value would go to
    candidates = [
        m for m in expected.members if not _tags_disjoint(provided, m)
    ] or list(expected.members)
    results = [_compare(provided, m, path) for m in candidates]
    best = min(results, key=lambda issues: _SEVERITY[_worst(issues)])
    if not best or len(candidates) == 1:
        return best
    if _worst(best) == "unknown":
        return best
    alternatives = ", ".join(_describe(m) for m in expected.members)
    return [
        Issue(
            path,
            "incompatible",
            f"{_describe(provided)} matches none of the alternatives: {alternatives}",
        )
    ]


def _may_convert_to_array(node: SchemaNode) -> bool:
    """Whether some values of ``node`` are numbers or nested lists of them."""
    if isinstance(node, ScalarSchema):
        return node.type in ("number", "integer")
    if isinstance(node, LiteralSchema):
        return any(
            isinstance(v, (int, float)) and not isinstance(v, bool) for v in node.values
        )
    return isinstance(node, SequenceSchema)


def _tags_disjoint(provided: SchemaNode, member: SchemaNode) -> bool:
    """Whether two models have a tag (``Literal`` field) in common with no value in common."""
    if not (isinstance(provided, ObjectSchema) and isinstance(member, ObjectSchema)):
        return False
    for key, tag in member.properties.items():
        other = provided.properties.get(key)
        if (
            isinstance(tag, LiteralSchema)
            and isinstance(other, LiteralSchema)
            and not any(_same_value(v, w) for v in other.values for w in tag.values)
        ):
            return True
    return False


def _worst(issues: Sequence[Issue]) -> Verdict:
    return Compatibility(tuple(issues)).verdict


def _same_value(a: Any, b: Any) -> bool:
    """Equal as JSON values: unlike in Python, ``true`` is not ``1``."""
    return type(a) is type(b) and a == b


def _describe(node: SchemaNode) -> str:
    """A short description of ``node`` for messages, like ``"an array of shape (3,)"``."""
    if isinstance(node, ArraySchema):
        shape = "any shape" if node.shape is None else f"shape {node.shape}"
        return f"an array of {shape} and dtype {node.dtype or 'any'}"
    if isinstance(node, LiteralSchema):
        return "one of " + ", ".join(json.dumps(v) for v in node.values)
    if isinstance(node, ObjectSchema):
        return "an object"
    if isinstance(node, SequenceSchema):
        return "a list"
    if isinstance(node, ScalarSchema):
        return {"integer": "an integer", "null": "null"}.get(
            node.type, f"a {node.type}"
        )
    return "any value"


# The keywords for a lower and an upper bound, with their exclusive versions
_BOUNDS = (
    ("minimum", "exclusiveMinimum", 1),
    ("maximum", "exclusiveMaximum", -1),
)
_LENGTH_BOUNDS = {
    "string": ("minLength", "maxLength"),
    "array": ("minItems", "maxItems"),
}


def _bound(schema: Mapping, inclusive: str, exclusive: str) -> tuple[Any, bool] | None:
    """A numeric bound as ``(value, is_exclusive)``, or ``None`` if there isn't one.

    The tighter of the two keywords, if both are there.
    """
    bounds = []
    if inclusive in schema:
        bounds.append((schema[inclusive], False))
    if isinstance(schema.get(exclusive), (int, float)):
        bounds.append((schema[exclusive], True))
    if not bounds:
        return None
    sign = 1 if inclusive == "minimum" else -1
    # Tightest: largest lower bound (or smallest upper), exclusive breaking ties
    return max(bounds, key=lambda b: (sign * b[0], b[1]))


def _compare_bounds(
    provided: Mapping, expected: Mapping, path: str, what: str
) -> list[Issue]:
    """Whether ``provided``'s numeric bounds are at least as tight as ``expected``'s."""
    issues = []
    for inclusive, exclusive, sign in _BOUNDS:
        want = _bound(expected, inclusive, exclusive)
        if want is None:
            continue
        have = _bound(provided, inclusive, exclusive)
        ok = have is not None and (
            sign * have[0] > sign * want[0]
            or (have[0] == want[0] and (have[1] or not want[1]))
        )
        if not ok:
            word = "at least" if sign == 1 else "at most"
            strict = "more than" if sign == 1 else "less than"
            bound = f"{strict if want[1] else word} {want[0]}"
            issues.append(
                Issue(
                    path,
                    "incompatible",
                    f"expected {what} {bound}, which isn't guaranteed",
                )
            )
    return issues


def _compare_lengths(
    provided: Mapping, expected: Mapping, path: str, kind: str, provided_max: Any
) -> list[Issue]:
    """Whether ``provided``'s length bounds are at least as tight as ``expected``'s.

    ``provided_max`` is the most items or characters ``provided`` allows, or
    ``None`` if there is no limit.
    """
    low, high = _LENGTH_BOUNDS[kind]
    unit = "characters" if kind == "string" else "items"
    issues = []
    if provided.get(low, 0) < expected.get(low, 0):
        issues.append(
            Issue(path, "incompatible", f"expected at least {expected[low]} {unit}")
        )
    if high in expected and (provided_max is None or provided_max > expected[high]):
        issues.append(
            Issue(path, "incompatible", f"expected at most {expected[high]} {unit}")
        )
    return issues


def _value_issues(schema: Mapping, value: Any, path: str) -> list[Issue]:
    """The constraints of scalar ``schema`` that literal ``value`` breaks."""
    issues = []
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        for inclusive, exclusive, sign in _BOUNDS:
            bound = _bound(schema, inclusive, exclusive)
            if bound is not None and not (
                sign * value > sign * bound[0] or (value == bound[0] and not bound[1])
            ):
                issues.append(
                    Issue(
                        path,
                        "incompatible",
                        f"{value!r} is out of bounds ({inclusive} {bound[0]})",
                    )
                )
    if isinstance(value, str):
        if len(value) < schema.get("minLength", 0) or len(value) > schema.get(
            "maxLength", len(value)
        ):
            issues.append(
                Issue(path, "incompatible", f"{value!r} has the wrong length")
            )
        if "pattern" in schema and not re.search(schema["pattern"], value):
            issues.append(
                Issue(
                    path,
                    "incompatible",
                    f"{value!r} doesn't match {schema['pattern']!r}",
                )
            )
    return issues


def _shape_dims(schema: Mapping) -> list[frozenset | None]:
    """The sizes each dimension of an array schema accepts, ``None`` for any size.

    Unlike ``ArraySchema.shape``, this keeps the 1 that a fixed size N also
    accepts, because the runtime broadcasts it.
    """
    dims = []
    for dim in schema.get("properties", {}).get("shape", {}).get("prefixItems", ()):
        if "const" in dim:
            dims.append(frozenset([dim["const"]]))
        elif "enum" in dim:
            dims.append(frozenset(dim["enum"]))
        else:
            dims.append(None)
    return dims


def _accepted_dtypes(schema: Mapping) -> frozenset[str] | None:
    """The dtypes an array schema accepts (including castable ones), if it lists them."""
    enum = schema.get("properties", {}).get("dtype", {}).get("enum")
    return None if enum is None else frozenset(enum)


def _example(schema: SchemaNode, seed: int = 42) -> Any:
    """An example payload that validates against ``schema``, for tests.

    Arrays get random data in [0, 100) of their declared dtype (float64 if
    open), base64-encoded, with every dimension of size 1 so it broadcasts to
    any fixed size.
    """
    return fold(partial(_example_of, np.random.RandomState(seed)), schema)


def _example_of(rng: np.random.RandomState, node: SchemaNode, results: dict) -> Any:
    raw = node.schema
    if isinstance(node, ArraySchema):
        shape = (1,) if node.shape is None else (1,) * len(node.shape)
        dtype = node.dtype or "float64"
        data = rng.uniform(0, 100, shape).astype(dtype)
        return {
            "object_type": "array",
            "shape": list(shape),
            "dtype": dtype,
            "data": {
                "buffer": base64.b64encode(data.tobytes()).decode(),
                "encoding": "base64",
            },
        }
    if isinstance(node, LiteralSchema):
        return node.values[0]
    if raw.get("examples"):
        return raw["examples"][0]
    if isinstance(node, UnionSchema):
        not_null = (
            results[i]
            for i, m in enumerate(node.members)
            if not (isinstance(m, ScalarSchema) and m.type == "null")
        )
        return next(not_null, None)
    if isinstance(node, ObjectSchema):
        return {k: results[k] for k in node.properties}
    if isinstance(node, SequenceSchema):
        if node.prefix:
            return [results[i] for i in range(len(node.prefix))]
        return [results[...]] * raw.get("minItems", 1) if ... in results else []
    if isinstance(node, ScalarSchema):
        if node.type == "string":
            return "a" * max(raw.get("minLength", 1), 1)
        if node.type == "integer":
            if "exclusiveMinimum" in raw:
                return raw["exclusiveMinimum"] + 1
            return raw.get("minimum", 0)
        if node.type == "number":
            if "exclusiveMinimum" in raw:
                return raw["exclusiveMinimum"] + 0.1
            return float(raw.get("minimum", 0.0))
        if node.type == "boolean":
            return True
    return None


def _is_sequence(value: Any) -> bool:
    return isinstance(value, Sequence) and not isinstance(value, (str, bytes))


def _pick_union_member(value: Any, schema: UnionSchema) -> SchemaNode | None:
    """The member the server would validate ``value`` as, or ``None`` if none would.

    As in pydantic's unions (in "smart" mode): a member that takes ``value`` as
    it is wins over one that would convert it, and among those that take it
    equally, the model that declares most of its keys, then the leftmost. In
    a discriminated union, only the members whose tag ``value`` sets.
    Except that ``Any`` loses to every other member that takes it equally.
    """
    members = [
        m
        for m, tags in zip(schema.members, schema._member_tags(), strict=True)
        # pydantic rejects a member of a discriminated union without its tag,
        # even one with a default, so a tag left out of `required` still counts
        if not (tags and isinstance(value, Mapping)) or tags <= value.keys()
    ]
    for takes in ("_accepts", "_converts"):
        candidates = [m for m in members if getattr(m, takes)(value)]
        specific = [m for m in candidates if not isinstance(m, AnySchema)]
        if candidates:
            # max() keeps the first of equals, so the leftmost wins a tie
            return max(specific or candidates, key=lambda m: _keys_declared(m, value))
    return None


def _keys_declared(node: SchemaNode, value: Any) -> int:
    if not isinstance(node, ObjectSchema):  # only takes a Mapping
        return 0
    return len(value.keys() & node.properties)


# The Python types each JSON scalar type accepts
_SCALAR_PYTHON_TYPES = {
    "string": str,
    "integer": int,
    "number": (int, float),
    "boolean": bool,
    "null": type(None),
}


def _is_json_scalar(value: Any) -> bool:
    # Numpy scalars subclass Python ones but are left out on purpose: the SDK
    # sends anything with ``__array__`` as an array, not a JSON scalar.
    return isinstance(value, (str, int, float, type(None))) and not hasattr(
        value, "dtype"
    )
