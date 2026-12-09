# Copyright 2025 Pasteur Labs. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
from pydantic import BaseModel, Field

from tesseract_core.runtime import Array, Float32
from tesseract_core.runtime.experimental import PythonFunction

# Built-in data: position and velocity of a unit harmonic oscillator, started at
# three different phases and sampled over one period.
T = np.linspace(0, 2 * np.pi, 201, dtype=np.float32)
PHASES = np.array([[0.0], [0.5], [1.0]], dtype=np.float32)
SIGNALS = {"x": np.sin(T + PHASES), "v": np.cos(T + PHASES)}


class ConstraintInputs(BaseModel):
    signals: dict[str, Array[(None, None), Float32]] = Field(
        description="Signals of shape (batch, time): position 'x' and velocity 'v'."
    )
    t: Array[(None,), Float32] | None = Field(
        None, description="Time grid of shape (time,)."
    )


class ConstraintOutputs(BaseModel):
    residual: Array[(None, None), Float32] = Field(
        description="Residual of shape (batch, time), zero where the constraint holds."
    )


Constraint = PythonFunction(
    ConstraintInputs, ConstraintOutputs, name="constraint", globals={"np": np}
)


class InputSchema(BaseModel):
    constraint: Constraint = Field(
        description=(
            "Python source of a function `constraint(signals, t)` returning the "
            "residual of a constraint the signals should satisfy. `np` is NumPy."
        )
    )


class OutputSchema(BaseModel):
    rms: Array[(None,), Float32] = Field(
        description="Root-mean-square residual of each signal in the batch."
    )


def apply(inputs: InputSchema) -> OutputSchema:
    residual = inputs.constraint(signals=SIGNALS, t=T)["residual"]
    return OutputSchema(rms=np.sqrt(np.mean(np.square(residual), axis=-1)))
