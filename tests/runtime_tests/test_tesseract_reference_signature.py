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


# Takes and returns something other than the signature asks for
MISMATCHING_API = """
from pydantic import BaseModel


class InputSchema(BaseModel):
    a: float


class OutputSchema(BaseModel):
    b: float


def apply(inputs):
    return OutputSchema(b=inputs.a)
"""


def _reference(example: str) -> dict:
    return {"type": "api_path", "ref": str(EXAMPLES / example / "tesseract_api.py")}


@pytest.fixture
def mismatching(tmp_path) -> dict:
    api = tmp_path / "tesseract_api.py"
    api.write_text(MISMATCHING_API)
    return {"type": "api_path", "ref": str(api)}


def test_matching_reference_is_accepted_and_callable():
    inputs = InputSchema(greeter=_reference("helloworld"))
    assert inputs.greeter.apply({"name": "Ada"}) == {"greeting": "Hello Ada!"}


def test_mismatching_reference_is_rejected_with_reasons(mismatching):
    with pytest.raises(ValidationError) as exc:
        InputSchema(greeter=mismatching)
    message = str(exc.value)
    assert "inputs.name: provided, but not accepted" in message
    assert "outputs.greeting: required, but not provided" in message


def test_reference_without_signature_is_not_checked(mismatching):
    class Unsigned(BaseModel):
        greeter: TesseractReference

    Unsigned(greeter=mismatching)


def test_an_output_that_may_be_missing_must_be_optional_in_the_signature(tmp_path):
    """A Tesseract leaves an output it didn't set out of its response.

    So a signature can only rely on that output by giving it a default too.
    """
    api = tmp_path / "tesseract_api.py"
    api.write_text(
        "from pydantic import BaseModel\n"
        "class InputSchema(BaseModel):\n"
        "    name: str\n"
        "class OutputSchema(BaseModel):\n"
        "    greeting: str = 'Hello'\n"
        "def apply(inputs):\n"
        "    return OutputSchema()\n"
    )
    reference = {"type": "api_path", "ref": str(api)}

    with pytest.raises(ValidationError, match=r"outputs\.greeting: required, but may"):
        InputSchema(greeter=reference)

    class MaybeGreeting(BaseModel):
        greeting: str = "Hi"

    class Lenient(BaseModel):
        greeter: TesseractReference[GreeterInputs, MaybeGreeting]

    Lenient(greeter=reference)
