# Function-valued inputs with `PythonFunction`

{gh-tree}`View on GitHub <examples/python_function>`

## Context

Some Tesseracts are generic over a piece of user logic: a loss, a constraint, a
boundary condition. `PythonFunction` declares an input whose value is the Python
source of such a function, together with its signature. The Tesseract runs the
function in-process, on its own data, without a round-trip per call.

```{note}
`PythonFunction` lives in `tesseract_core.runtime.experimental`.
```

```{warning}
A `PythonFunction` input executes code sent by the client, with the permissions of
the Tesseract. There is no sandboxing. Only use it where whoever can call the
Tesseract is trusted to run code in it.
```

## Example Tesseract (`examples/python_function`)

The example holds position and velocity signals of a harmonic oscillator, and
reports how well they satisfy a constraint that the caller supplies. The
function's signature is declared as two models, one for its keyword arguments and
one for the dict it returns:

```{literalinclude} ../../../../examples/python_function/tesseract_api.py
:start-at: class ConstraintInputs
:end-before: class OutputSchema
:language: python
```

When the input is validated, the source is executed in a fresh namespace that
holds the given `globals` (here, `np`), and the function it defines is checked
against `ConstraintInputs`. Each parameter must be one of its fields, and every
required field must be a parameter. Optional fields, like `t`, may be left out.
`apply` then calls it like any function:

```{literalinclude} ../../../../examples/python_function/tesseract_api.py
:pyobject: apply
:language: python
```

The call passes the function only the arguments it declares, and returns a dict
keyed by the fields of `ConstraintOutputs`. A function may return a bare value
instead if there is a single output, as below. Arguments and return values are not
validated against the declared models, which document the contract in the input's
schema.

From a client, the function is a plain string:

```python
from tesseract_core import Tesseract

source = '''
def constraint(signals, t):
    return np.gradient(signals["x"], t, axis=-1) - signals["v"]
'''

with Tesseract.from_source("examples/python_function/tesseract_api.py") as t:
    t.apply({"constraint": source})
# {'rms': array([0.00011659, 0.00076012, 0.00132346], dtype=float32)}
```

A function that doesn't fit the signature, doesn't compile, or imports a package
the Tesseract doesn't have fails validation of the request, with the original
error in the message:

```python
t.apply({"constraint": "def constraint(x, v):\n    return x - v\n"})
# ValidationError: 1 validation error for endpoint apply
# body.inputs.constraint
#   Value error, constraint() takes parameter(s) ['x', 'v'], which are not
#   inputs; the inputs are ['signals', 't'] [type=value_error, ...]
```

## Schema

In the Tesseract's OpenAPI schema, the input is a string with `"format":
"python"`. Its `x-tesseract-function` entry names the function, refers to the
schemas of its input and output models, which are ordinary definitions, and lists
the globals the source may use:

```json
"constraint": {
  "type": "string",
  "format": "python",
  "title": "Constraint",
  "description": "Python source of a function `constraint(signals, t)` ...",
  "x-tesseract-function": {
    "name": "constraint",
    "input": {"$ref": "#/components/schemas/ConstraintInputs"},
    "output": {"$ref": "#/components/schemas/ConstraintOutputs"},
    "globals": [{"name": "np", "kind": "module", "description": "NumPy"}]
  }
}
```

A validated value serializes back to its source code, so the same type can be
used for an output, and that output fed to another Tesseract's input. It also
pickles as its source, and is bound again when unpickled, for example in data
loader workers started with `spawn`.
