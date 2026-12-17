# Copyright 2025 Pasteur Labs. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

from pydantic import BaseModel, Field

from tesseract_core.runtime.experimental import TesseractReference


class GreeterInputs(BaseModel):
    name: str = Field(description="Name of the person to greet.")


class GreeterOutputs(BaseModel):
    greeting: str = Field(description="The greeting.")


class InputSchema(BaseModel):
    target: TesseractReference[GreeterInputs, GreeterOutputs] = Field(
        description="Tesseract to call. Its apply must take a name and return a greeting."
    )


class OutputSchema(BaseModel):
    result: str = Field(description="Result of the Tesseract calls.")


def apply(inputs: InputSchema) -> OutputSchema:
    result = inputs.target.apply({"name": "Alice"})["greeting"]
    result += " " + inputs.target.apply({"name": "Bob"})["greeting"]

    return OutputSchema(result=result)
