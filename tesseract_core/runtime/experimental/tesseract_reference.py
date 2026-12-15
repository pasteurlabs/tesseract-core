# Copyright 2025 Pasteur Labs. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

import warnings
from dataclasses import dataclass
from typing import (
    Annotated,
    Any,
)

from pydantic import (
    BaseModel,
    GetCoreSchemaHandler,
    GetJsonSchemaHandler,
)
from pydantic.json_schema import JsonSchemaValue
from pydantic_core import CoreSchema, core_schema


class TesseractReference:
    """Allows passing a reference to another Tesseract as input.

    References are passed as ``{"type": ..., "ref": ...}``, where ``type`` is one of
    ``"api_path"``, ``"image"``, or ``"url"``, and ``ref`` locates the Tesseract
    accordingly (a path to a ``tesseract_api.py``, an image name, or a URL).

    ``TesseractReference[In, Out]`` also declares what the referenced Tesseract's
    ``apply`` must accept and return: the inputs your Tesseract sends it (``In``)
    and the outputs it reads back (``Out``), as pydantic models. The models are
    published in the field's JSON schema under ``x-tesseract-signature``. When a
    reference is validated, the referenced Tesseract's schema is checked against
    them with :func:`tesseract_core.sdk.schema_tree.compatible`: every input
    ``In`` describes must be valid input to it, and every output it can return
    must be valid under ``Out``. A reference that fails this check is rejected
    with the reasons. A reference the check can't decide either way, for example
    because the Tesseract's outputs are typed ``Any``, is accepted.

    Example:
        >>> class GreetInputs(BaseModel):
        ...     name: str
        >>> class GreetOutputs(BaseModel):
        ...     greeting: str
        >>> class InputSchema(BaseModel):
        ...     greeter: TesseractReference[GreetInputs, GreetOutputs]
    """

    def __class_getitem__(
        cls, signature: tuple[type[BaseModel], type[BaseModel]]
    ) -> Any:
        """``TesseractReference[In, Out]``: a reference with a declared signature."""
        if not (isinstance(signature, tuple) and len(signature) == 2):
            raise TypeError("use TesseractReference[In, Out], with two pydantic models")
        for arg, model in zip(("In", "Out"), signature, strict=True):
            if not (isinstance(model, type) and issubclass(model, BaseModel)):
                raise TypeError(f"{arg} must be a pydantic model class, got {model!r}")
        return Annotated[cls, _ReferenceSignature(*signature)]

    def __init__(self, tesseract: Any) -> None:
        self._tesseract = tesseract
        self._reference: dict[str, str] | None = None

    def __getattr__(self, name: str) -> Any:
        """Delegate attribute access to the underlying Tesseract instance."""
        return getattr(self._tesseract, name)

    @classmethod
    def _get_tesseract_class(cls) -> type:
        """Lazy import of Tesseract class. Avoids hard dependency of Tesseract runtime on Tesseract SDK."""
        try:
            from tesseract_core import Tesseract

            return Tesseract
        except ImportError:
            raise ImportError(
                "Tesseract class not found. Ensure tesseract_core is installed and configured correctly."
            ) from ImportError

    @classmethod
    def __get_pydantic_core_schema__(
        cls, source_type: Any, handler: GetCoreSchemaHandler
    ) -> CoreSchema:
        """Generate Pydantic core schema for TesseractReference."""

        def validate_tesseract_reference(v: Any) -> "TesseractReference":
            if isinstance(v, cls):
                return v

            if not (isinstance(v, dict) and "type" in v and "ref" in v):
                raise ValueError(
                    f"Expected dict with 'type' and 'ref' keys, got {type(v)}"
                )

            tesseract_type = v["type"]
            ref = v["ref"]

            if tesseract_type not in ("api_path", "image", "url"):
                raise ValueError(
                    f"Invalid tesseract type '{tesseract_type}'. Expected 'api_path', 'image' or 'url'."
                )

            Tesseract = cls._get_tesseract_class()
            if tesseract_type == "api_path":
                tesseract = Tesseract.from_tesseract_api(ref)
            elif tesseract_type == "image":
                tesseract = Tesseract.from_image(ref)
                tesseract.serve()
            elif tesseract_type == "url":
                tesseract = Tesseract.from_url(ref)

            result = cls(tesseract)
            result._reference = {
                "type": tesseract_type,
                "ref": ref,
            }
            return result

        def serialize_tesseract_reference(v: "TesseractReference") -> dict[str, str]:
            if v._reference is None:
                raise ValueError(
                    "TesseractReference cannot be serialized without originating reference metadata."
                )
            return dict(v._reference)

        return core_schema.no_info_plain_validator_function(
            validate_tesseract_reference,
            serialization=core_schema.plain_serializer_function_ser_schema(
                serialize_tesseract_reference,
            ),
        )

    @classmethod
    def __get_pydantic_json_schema__(
        cls, core_schema: CoreSchema, handler: GetJsonSchemaHandler
    ) -> JsonSchemaValue:
        """Generate JSON schema for OpenAPI."""
        return {
            "type": "object",
            "title": "TesseractReference",
            "x-tesseract-type": "TesseractReference",
            "properties": {
                "type": {
                    "type": "string",
                    "enum": ["api_path", "image", "url"],
                    "description": "Type of tesseract reference",
                },
                "ref": {
                    "type": "string",
                    "description": "URL or file path to the tesseract",
                },
            },
            "required": ["type", "ref"],
            "additionalProperties": False,
        }


@dataclass(frozen=True)
class _ReferenceSignature:
    """Pydantic metadata that makes a ``TesseractReference`` field check a signature."""

    In: type[BaseModel]
    Out: type[BaseModel]

    def __get_pydantic_core_schema__(
        self, source: Any, handler: GetCoreSchemaHandler
    ) -> CoreSchema:
        return core_schema.no_info_after_validator_function(
            self._check, handler(source)
        )

    def __get_pydantic_json_schema__(
        self, schema: CoreSchema, handler: GetJsonSchemaHandler
    ) -> JsonSchemaValue:
        # Generating the models' own core schemas through the handler registers them
        # as definitions of the document being built and returns $refs to them.
        return {
            **handler(schema),
            "x-tesseract-signature": {
                "input": handler(self.In.__pydantic_core_schema__),
                "output": handler(self.Out.__pydantic_core_schema__),
            },
        }

    def _check(self, reference: TesseractReference) -> TesseractReference:
        """Reject ``reference`` if its ``apply`` doesn't fit the signature."""
        # Lazy, like the Tesseract class: the SDK is needed to reach the reference.
        # Inside a built Tesseract the SDK is whichever version its requirements
        # install, which may predate the check.
        try:
            from tesseract_core.sdk import schema_tree

            schema_tree.compatible  # noqa: B018
        except (ImportError, AttributeError):
            warnings.warn(
                "the installed tesseract_core SDK can't check the signature of "
                f"TesseractReference[{self.In.__name__}, {self.Out.__name__}]; "
                "upgrade it to check references before they are called",
                stacklevel=2,
            )
            return reference

        schema = reference._tesseract.openapi_schema
        accepts = schema_tree.parse(schema, "#/components/schemas/Apply_InputSchema")
        returns = schema_tree.parse(schema, "#/components/schemas/Apply_OutputSchema")
        # What is sent is serialized from In; what comes back is validated into Out
        sends = schema_tree.parse(self.In.model_json_schema(mode="serialization"))
        expects = schema_tree.parse(self.Out.model_json_schema(mode="validation"))
        problems = [
            f"{side}.{issue}"
            for side, result in (
                ("inputs", schema_tree.compatible(sends, accepts)),
                ("outputs", schema_tree.compatible(returns, expects)),
            )
            for issue in result.issues
            if issue.verdict == "incompatible"
        ]
        if problems:
            raise ValueError(
                f"the referenced Tesseract doesn't match the signature "
                f"({self.In.__name__} -> {self.Out.__name__}):\n  "
                + "\n  ".join(problems)
            )
        return reference
