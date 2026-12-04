# Copyright 2025 Pasteur Labs. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Wording of payload validation errors, shared by the CLI, the HTTP server and in-process calls."""

from collections.abc import Mapping
from typing import Any

from pydantic import BaseModel

# Prefixes pydantic puts in front of messages raised by validators.
_VALIDATOR_MESSAGE_PREFIXES = ("Value error, ", "Assertion failed, ")


def _fields_at(schema: type[BaseModel], loc: tuple) -> list[str] | None:
    """Return the field names of the model found at ``loc`` within ``schema``.

    Only follows fields that are models themselves; returns None if ``loc`` leads
    anywhere else (into a list, dict, union, ...).
    """
    model = schema
    for part in loc:
        fields = {f.alias or name: f for name, f in model.model_fields.items()}
        if part not in fields:
            return None
        model = fields[part].annotation
        if not (isinstance(model, type) and issubclass(model, BaseModel)):
            return None
    return [f.alias or name for name, f in model.model_fields.items()]


def reword_message(error: Mapping[str, Any], schema: type[BaseModel] | None) -> str:
    """Return the message to show for a pydantic error raised while validating a payload.

    ``error`` is an entry of ``ValidationError.errors()``, with its ``loc`` relative to
    ``schema``. Messages that are generic in pydantic are made specific to the payload
    (such as which fields are expected where an unknown one was given).
    """
    if error["type"] == "missing":
        return "Missing required field"

    if error["type"] == "extra_forbidden":
        valid_fields = None if schema is None else _fields_at(schema, error["loc"][:-1])
        if valid_fields is None:
            return "Unexpected field, not declared in the schema"
        return f"Unexpected field (expected one of: {', '.join(valid_fields)})"

    message = error["msg"]
    for prefix in _VALIDATOR_MESSAGE_PREFIXES:
        message = message.removeprefix(prefix)
    return message
