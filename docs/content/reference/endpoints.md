# Endpoints (`tesseract_api.py`)

## Required endpoints

### `apply`

```{eval-rst}
.. autofunction:: tesseract_core.runtime.app_cli.apply
```

## Optional endpoints

### `jacobian`

```{eval-rst}
.. autofunction:: tesseract_core.runtime.app_cli.jacobian
```

### `jacobian_vector_product`

```{eval-rst}
.. autofunction:: tesseract_core.runtime.app_cli.jacobian_vector_product
```

### `vector_jacobian_product`

```{eval-rst}
.. autofunction:: tesseract_core.runtime.app_cli.vector_jacobian_product
```

### `abstract_eval`

```{eval-rst}
.. autofunction:: tesseract_core.runtime.app_cli.abstract_eval
```

## Generated endpoints

Every Tesseract also gets these endpoints, without you writing them:

- `health` reports whether the Tesseract is up.
- `validate_<endpoint>` checks inputs without running the endpoint (see below).
- `test` runs a regression test against one of your endpoints (see [](testing-a-tesseract)).
- `check_gradients` compares your gradient endpoints against finite differences, if you implement any (see [](../how-to/check-gradients.md)).

Over HTTP, `test` and `check_gradients` are only exposed when the Tesseract is [served in debug mode](../how-to/debugging.md).

### `validate_<endpoint>`

Every endpoint that takes a payload (`apply`, and each optional endpoint the Tesseract implements) gets a `validate_<endpoint>` twin, such as `validate_apply` or `validate_jacobian`. It takes exactly the same payload, validates it exactly as the endpoint would and reports the same errors, but doesn't run the endpoint. A valid payload returns nothing.

Use it to check inputs before committing to a run, for example:

- over HTTP: `POST /validate_apply` returns 200, or 422 with the same error details as `POST /apply`;
- on the command line: `tesseract-runtime validate-apply '{"inputs": ...}'` exits with 0, or with 2 and the same message as `apply`;
- from Python: `tesseract.validate("apply", inputs=...)` returns `None`, or raises the same `ValidationError` as `tesseract.apply(...)`. It takes the same arguments as the endpoint's method.
