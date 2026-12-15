# Copyright 2025 Pasteur Labs. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

import pytest
from pydantic import BaseModel, ValidationError

from tesseract_core.runtime.experimental import TesseractReference

EXAMPLES = Path(__file__).parents[2] / "examples"


class GreeterInputs(BaseModel):
    name: str


class GreeterOutputs(BaseModel):
    greeting: str


class InputSchema(BaseModel):
    greeter: TesseractReference[GreeterInputs, GreeterOutputs]


def _reference(example: str) -> dict:
    return {"type": "api_path", "ref": str(EXAMPLES / example / "tesseract_api.py")}


def test_signature_is_published_in_the_schema():
    schema = InputSchema.model_json_schema()
    field = schema["properties"]["greeter"]
    assert field["x-tesseract-type"] == "TesseractReference"
    signature = field["x-tesseract-signature"]
    assert signature["input"]["properties"].keys() == {"name"}
    assert signature["output"]["properties"].keys() == {"greeting"}


def test_matching_reference_is_accepted_and_callable():
    inputs = InputSchema(greeter=_reference("helloworld"))
    assert inputs.greeter.apply({"name": "Ada"}) == {"greeting": "Hello Ada!"}


def test_mismatching_reference_is_rejected_with_reasons():
    with pytest.raises(ValidationError) as exc:
        InputSchema(greeter=_reference("vectoradd"))
    message = str(exc.value)
    assert "inputs.name: provided, but not accepted" in message
    assert "outputs.greeting: required, but not provided" in message


def test_reference_without_signature_is_not_checked():
    class Unsigned(BaseModel):
        greeter: TesseractReference

    Unsigned(greeter=_reference("vectoradd"))
