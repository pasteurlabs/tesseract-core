# Copyright 2025 Pasteur Labs. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Schema type for inputs whose value is the Python source of a function."""

from __future__ import annotations

import hashlib
import importlib
import inspect
import linecache
import pickle
import re
import sys
import types
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import cached_property
from typing import Annotated, Any, no_type_check

from pydantic import BaseModel, GetCoreSchemaHandler, GetJsonSchemaHandler
from pydantic.json_schema import JsonSchemaValue
from pydantic_core import CoreSchema, core_schema


class PythonFunctionError(ValueError):
    """Source code given for a ``PythonFunction`` cannot be bound to its signature.

    A ``ValueError``, so that pydantic reports it as a validation error.
    """


class BoundPythonFunction:
    """The validated value of a ``PythonFunction`` field.

    Call it with keyword arguments named after the input model's fields. It returns a
    dict keyed by the output model's fields. ``source`` holds the code it was bound
    from, which is also what it serializes and pickles to.
    """

    __slots__ = ("_accepted", "_fn", "_signature", "source")

    def __init__(
        self,
        signature: _PythonFunctionSignature,
        source: str,
        fn: Callable[..., Any],
        accepted: frozenset[str] | None,
    ) -> None:
        self._signature = signature
        self.source = source
        self._fn = fn
        # Names of the parameters to pass, or None if the function takes **kwargs.
        self._accepted = accepted

    def __call__(self, **kwargs: Any) -> dict[str, Any]:
        """Call the function with the input fields as keyword arguments."""
        if self._accepted is not None:
            kwargs = {k: v for k, v in kwargs.items() if k in self._accepted}
        result = self._fn(**kwargs)
        sig = self._signature
        if not isinstance(result, dict):
            if len(sig.output_fields) != 1:
                raise TypeError(
                    f"{sig.name}() must return a dict with keys {list(sig.output_fields)}, "
                    f"got {type(result).__name__}"
                )
            return {sig.output_fields[0]: result}
        missing = [k for k in sig.required_outputs if k not in result]
        if missing:
            raise TypeError(f"{sig.name}() did not return output(s) {missing}")
        return result

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, BoundPythonFunction):
            return NotImplemented
        return self._signature is other._signature and self.source == other.source

    def __hash__(self) -> int:
        return hash((id(self._signature), self.source))

    def __repr__(self) -> str:
        return f"<BoundPythonFunction {self._signature.name!r}>"

    def __reduce__(self) -> tuple:
        # Pickle as source and bind again on load, e.g. in a spawned worker process.
        return (_rebind, (self._signature, self.source))


def _summary(obj: Any) -> str | None:
    """First sentence of an object's docstring, on one line."""
    doc = inspect.getdoc(obj)
    if not doc:
        return None
    paragraph = doc.split("\n\n", 1)[0].splitlines()
    # Drop reST underlines, such as the "=====" under a module's title
    text = " ".join(line.strip() for line in paragraph if line.strip(" =-~^")).strip()
    sentence = re.match(r"(.+?[.!?])(?:\s|$)", text)
    return (sentence.group(1) if sentence else text) or None


def _annotation(annotation: Any) -> str:
    # Postponed annotations are strings already; don't quote them again
    return (
        annotation
        if isinstance(annotation, str)
        else inspect.formatannotation(annotation)
    )


def _call_signature(name: str, value: Callable[..., Any]) -> str | None:
    """``name(a: int, *, b: float = 1.0) -> str``, with annotations as written."""
    try:
        sig = inspect.signature(value)
    except (TypeError, ValueError):
        return None
    parts = []
    keyword_only_marked = False
    for p in sig.parameters.values():
        if p.kind is p.KEYWORD_ONLY and not keyword_only_marked:
            parts.append("*")
        keyword_only_marked |= p.kind in (p.KEYWORD_ONLY, p.VAR_POSITIONAL)
        part = {p.VAR_POSITIONAL: "*", p.VAR_KEYWORD: "**"}.get(p.kind, "") + p.name
        annotated = p.annotation is not p.empty
        if annotated:
            part += f": {_annotation(p.annotation)}"
        if p.default is not p.empty:
            part += f" = {p.default!r}" if annotated else f"={p.default!r}"
        parts.append(part)
    text = f"{name}({', '.join(parts)})"
    if sig.return_annotation is not sig.empty:
        text += f" -> {_annotation(sig.return_annotation)}"
    return text


def _describe_global(name: str, value: Any) -> dict[str, str]:
    """How one of a PythonFunction's globals is advertised in the schema."""
    entry = {"name": name}
    if isinstance(value, types.ModuleType):
        entry["kind"] = "module"
    elif callable(value):
        entry["kind"] = "class" if isinstance(value, type) else "function"
        signature = _call_signature(name, value)
        if signature:
            entry["signature"] = signature
    else:
        # A constant: its type says enough, and its docstring would be the type's
        entry["kind"] = type(value).__name__
        return entry
    summary = _summary(value)
    if summary:
        entry["description"] = summary
    return entry


def _rebind(signature: _PythonFunctionSignature, source: str) -> BoundPythonFunction:
    return signature.bind(source)


def _restore_signature(
    In: type[BaseModel],
    Out: type[BaseModel],
    name: str,
    values: dict[str, Any],
    modules: dict[str, str],
) -> _PythonFunctionSignature:
    globals_ = {**values, **{k: importlib.import_module(m) for k, m in modules.items()}}
    return _PythonFunctionSignature(In, Out, name, globals_)


@dataclass(frozen=True, eq=False)
class _PythonFunctionSignature:
    """Pydantic metadata that makes ``BoundPythonFunction`` a ``PythonFunction`` field."""

    In: type[BaseModel]
    Out: type[BaseModel]
    name: str
    globals: Mapping[str, Any]

    @cached_property
    def output_fields(self) -> tuple[str, ...]:
        return tuple(self.Out.model_fields)

    @cached_property
    def required_outputs(self) -> tuple[str, ...]:
        return tuple(k for k, f in self.Out.model_fields.items() if f.is_required())

    def bind(self, source: str) -> BoundPythonFunction:
        """Execute ``source`` and check the function it defines against the signature."""
        try:
            fn = self._load(source)
            accepted = self._check_parameters(fn)
        except PythonFunctionError:
            raise
        except Exception as exc:
            # Pydantic turns only ValueErrors into validation errors; anything else
            # would reach the client as an opaque server error.
            raise PythonFunctionError(
                f"could not load function {self.name!r}: {type(exc).__name__}: {exc}"
            ) from exc
        return BoundPythonFunction(self, source, fn, accepted)

    def _load(self, source: str) -> Callable[..., Any]:
        digest = hashlib.sha256(source.encode()).hexdigest()[:12]
        filename = f"<PythonFunction {self.name} {digest}>"
        # Lets tracebacks show the lines of the user's code
        linecache.cache[filename] = (
            len(source),
            None,
            source.splitlines(keepends=True),
            filename,
        )
        module = types.ModuleType(f"tesseract_python_function_{self.name}")
        module.__dict__.update(self.globals)
        exec(compile(source, filename, "exec"), module.__dict__)  # noqa: S102
        fn = module.__dict__.get(self.name)
        if not callable(fn):
            defined = sorted(
                k
                for k, v in module.__dict__.items()
                if inspect.isfunction(v) and v.__code__.co_filename == filename
            )
            raise PythonFunctionError(
                f"source must define a function named {self.name!r}; "
                f"it defines functions {defined}"
            )
        return fn

    def _check_parameters(self, fn: Callable[..., Any]) -> frozenset[str] | None:
        """Check the parameters of ``fn`` against the input model's fields.

        Returns the names of the parameters, or None if ``fn`` takes ``**kwargs``.
        """
        fields = self.In.model_fields
        params = inspect.signature(fn).parameters
        where = f"{self.name}()"
        var_keyword = False
        for p in params.values():
            if p.kind is p.VAR_POSITIONAL:
                raise PythonFunctionError(
                    f"{where} may not take *{p.name}; inputs are passed by keyword "
                    f"as {list(fields)}"
                )
            if p.kind is p.POSITIONAL_ONLY:
                raise PythonFunctionError(
                    f"{where} may not take positional-only parameter {p.name!r}; "
                    f"inputs are passed by keyword as {list(fields)}"
                )
            var_keyword |= p.kind is p.VAR_KEYWORD
        named = [n for n, p in params.items() if p.kind is not p.VAR_KEYWORD]
        unknown = [n for n in named if n not in fields]
        if unknown:
            raise PythonFunctionError(
                f"{where} takes parameter(s) {unknown}, which are not inputs; "
                f"the inputs are {list(fields)}"
            )
        if var_keyword:
            return None
        missing = [n for n, f in fields.items() if f.is_required() and n not in params]
        if missing:
            raise PythonFunctionError(
                f"{where} must accept required input(s) {missing}; "
                f"the inputs are {list(fields)}"
            )
        return frozenset(named)

    def _validate(self, value: Any) -> BoundPythonFunction:
        if isinstance(value, BoundPythonFunction):
            if value._signature is self:
                return value
            value = value.source
        if not isinstance(value, str):
            raise PythonFunctionError(
                f"expected Python source code as a string, got {type(value).__name__}"
            )
        return self.bind(value)

    def __get_pydantic_core_schema__(
        self, _source: Any, _handler: GetCoreSchemaHandler
    ) -> CoreSchema:
        return core_schema.no_info_plain_validator_function(
            self._validate,
            serialization=core_schema.plain_serializer_function_ser_schema(
                lambda v: v.source
            ),
        )

    def __get_pydantic_json_schema__(
        self, _core_schema: CoreSchema, handler: GetJsonSchemaHandler
    ) -> JsonSchemaValue:
        # Generating the models' own core schemas through the handler registers them
        # as definitions of the document being built and returns $refs to them.
        function = {
            "name": self.name,
            "input": handler(self.In.__pydantic_core_schema__),
            "output": handler(self.Out.__pydantic_core_schema__),
        }
        if self.globals:
            # A list, not an object: clients may not keep the order of object keys
            function["globals"] = [
                _describe_global(name, value) for name, value in self.globals.items()
            ]
        return {"type": "string", "format": "python", "x-tesseract-function": function}

    @cached_property
    def _pickled_globals(self) -> tuple[dict[str, Any], dict[str, str]]:
        """Split globals into picklable values and modules, which go by name."""
        values, modules = {}, {}
        for key, value in self.globals.items():
            if isinstance(value, types.ModuleType):
                if sys.modules.get(value.__name__) is not value:
                    raise pickle.PicklingError(
                        f"cannot pickle PythonFunction {self.name!r}: global {key!r} "
                        f"is module {value.__name__!r}, which cannot be re-imported "
                        "by that name"
                    )
                modules[key] = value.__name__
                continue
            try:
                pickle.dumps(value)
            except Exception as exc:
                raise pickle.PicklingError(
                    f"cannot pickle PythonFunction {self.name!r}: global {key!r} "
                    f"({type(value).__name__}) is not picklable: {exc}"
                ) from exc
            values[key] = value
        return values, modules

    def __reduce__(self) -> tuple:
        return (
            _restore_signature,
            (self.In, self.Out, self.name, *self._pickled_globals),
        )


# typeguard's instrumentation calls globals(), which the parameter of that name shadows
@no_type_check
def PythonFunction(
    In: type[BaseModel],
    Out: type[BaseModel],
    *,
    name: str = "fn",
    globals: Mapping[str, Any] | None = None,
) -> Any:
    r"""Schema type for an input whose value is the Python source of a function.

    The value is a string of Python code that defines a function called ``name``.
    It is executed when the input is validated, in a fresh module namespace that
    starts out with ``globals`` (for example ``{"np": numpy}``). The function's
    parameters are then checked against the fields of ``In``: each parameter must
    be a field of ``In``, each required field of ``In`` must be a parameter (optional
    ones may be left out), and ``*args`` and positional-only parameters are not
    allowed. ``**kwargs`` accepts all fields. Any error while doing so, such as a
    ``SyntaxError`` or an ``ImportError`` for a package the Tesseract doesn't have,
    fails validation of the input, so a client receives it as a validation error
    (HTTP 422) carrying the original error message.

    .. warning::

       This runs code sent by the client, with the permissions of the Tesseract.
       There is no sandboxing. Only use it where whoever can call the Tesseract
       is trusted to run code in it.

    After validation, the field holds a callable. Call it with keyword arguments
    named after the fields of ``In``. It passes the function only the ones it
    declares, and returns a dict keyed by the fields of ``Out``. A function may also
    return a bare value if ``Out`` has exactly one field (unless that value is
    itself a dict). A missing required output raises ``TypeError``.

    ``In`` and ``Out`` document the function's contract and make up the field's
    JSON schema, where they appear as definitions referenced from the
    ``x-tesseract-function`` entry. Arguments and return values are not validated
    against them on each call, so calls add almost no overhead and native objects
    (NumPy arrays, PyTorch tensors that carry gradients, ...) pass through as is.

    The field serializes back to its source code, so a value of this type can be
    returned as an output and fed to another Tesseract as an input. The callable
    pickles as its source as well, and is bound again when unpickled, for example in
    worker processes started with ``spawn``. Modules in ``globals`` are pickled by
    name and imported again; other globals must be picklable.

    Args:
        In: Model whose fields are the function's (keyword) arguments.
        Out: Model whose fields are the keys of the dict the function returns.
        name: Name of the function the source has to define.
        globals: Names available to the source code, besides builtins.

    Returns:
        A type to annotate a schema field with.

    Example:
        >>> class ConstraintInputs(BaseModel):
        ...     x: Array[(None,), Float64] = Field(description="Positions.")
        ...     t: Array[(None,), Float64] | None = Field(None, description="Times.")
        >>> class ConstraintOutputs(BaseModel):
        ...     residual: Array[(None,), Float64] = Field(description="Residual.")
        >>> Constraint = PythonFunction(
        ...     ConstraintInputs,
        ...     ConstraintOutputs,
        ...     name="constraint",
        ...     globals={"np": np},
        ... )
        >>> class InputSchema(BaseModel):
        ...     constraint: Constraint = Field(description="r(x, t)")
        >>> inputs = InputSchema(
        ...     constraint="def constraint(x):\n    return np.abs(x) - 1\n"
        ... )
        >>> inputs.constraint(x=np.array([0.5, 2.0]), t=None)
        {'residual': array([-0.5,  1. ])}
    """
    for arg, model in (("In", In), ("Out", Out)):
        if not (isinstance(model, type) and issubclass(model, BaseModel)):
            raise TypeError(f"{arg} must be a pydantic model class, got {model!r}")
    if not name.isidentifier():
        raise ValueError(f"name must be a valid Python identifier, got {name!r}")
    signature = _PythonFunctionSignature(In, Out, name, dict(globals or {}))
    return Annotated[BoundPythonFunction, signature]
