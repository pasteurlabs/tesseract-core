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
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from functools import partial
from typing import Any, Literal, TypeVar

import numpy as np

__all__ = [
    "AnySchema",
    "ArraySchema",
    "LiteralSchema",
    "ObjectSchema",
    "ScalarSchema",
    "SchemaNode",
    "SequenceSchema",
    "UnionSchema",
    "UnsupportedSchema",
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
        without descending into ``value``. Judged as the server sees ``value``
        once the SDK has encoded it: arrays (numpy scalars included) as
        arrays, everything else as JSON.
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
        """``array_flags``, or ``object_type: "array"`` in older schemas."""
        if "array_flags" in schema:
            return True
        object_type = schema.get("properties", {}).get("object_type", {})
        return object_type.get("const") == "array"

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

    Read from ``array_dtype`` where the schema has it (tesseract-core#898).
    Older schemas only carry the dtype in the ``dtype`` property's
    ``examples``, with ``float64`` there for an open field too; an open field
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
            return self._parse_ref(schema["$ref"], schema)

        all_of = schema.get("allOf", ())
        if len(all_of) > 1:
            return _unsupported(f"'allOf' with {len(all_of)} members", schema)
        if all_of:
            return self.parse(all_of[0])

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

    Similar to :func:`ast.walk`. A ``$ref`` used in several places is a single
    shared node, so it is yielded once per use.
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
