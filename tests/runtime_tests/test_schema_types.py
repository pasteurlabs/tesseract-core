# Copyright 2025 Pasteur Labs. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

import base64
import json
from pathlib import Path

import numpy as np
import pytest
from pydantic import BaseModel, ValidationError

from tesseract_core.runtime.array_encoding import get_array_model
from tesseract_core.runtime.experimental import LazySequence
from tesseract_core.runtime.schema_types import (
    Array,
    ArrayFlags,
    Bool,
    Complex64,
    Differentiable,
    Float32,
    Float64,
    Int8,
    Int32,
    Int64,
    ShapeDType,
    UInt8,
    is_differentiable,
)
from tesseract_core.sdk import schema_tree


class MyModel(BaseModel):
    array_int: Array[(2, 3), Int64]
    array_float: Differentiable[Array[(None, 3), Float64]]
    array_bool: Array[..., Bool]
    scalar_int: Differentiable[Int32]


AbstractInt64 = ShapeDType[(2, 3), "int64"]


class MyAbstractModel(BaseModel):
    array_int: AbstractInt64


arr_int = np.array([[1, 2, 3], [4, 5, 6]])
arr_float = np.array([[1.0, 2.0, 3.0]])
arr_bool = np.array([True, False, True]).reshape(1, 1, 3)
scalar_int = np.int32(42)


def test_generic_array_type_repr():
    typ = Array[(2, 3), Int64]
    assert repr(typ) == "Array[(2, 3), 'int64']"


def test_flag_propagation():
    get_flags = lambda model, field: model.model_fields[field].annotation.flags
    assert get_flags(MyModel, "array_int") == ()
    assert get_flags(MyModel, "array_float") == (ArrayFlags.DIFFERENTIABLE,)
    assert get_flags(MyModel, "array_bool") == ()
    assert get_flags(MyModel, "scalar_int") == (ArrayFlags.DIFFERENTIABLE,)


def test_is_differentiable():
    assert is_differentiable(Array[(2, 3), Int64]) is False
    assert is_differentiable(Differentiable[Array[(2, 3), Int64]]) is True
    assert is_differentiable(Differentiable[Int32]) is True
    assert is_differentiable(Int32) is False


def test_model_creation():
    model = MyModel(
        array_int=arr_int,
        array_float=arr_float,
        array_bool=arr_bool,
        scalar_int=scalar_int,
    )

    assert isinstance(model, MyModel)
    assert isinstance(model.array_int, np.ndarray)
    assert isinstance(model.array_float, np.ndarray)
    assert isinstance(model.array_bool, np.ndarray)
    assert isinstance(model.scalar_int, np.int32)
    assert model.array_int.shape == (2, 3)
    assert model.array_float.shape == (1, 3)
    assert model.array_bool.shape == (1, 1, 3)

    assert np.array_equal(model.array_int, arr_int)
    assert np.array_equal(model.array_float, arr_float.reshape(1, 3))
    assert np.array_equal(model.array_bool, arr_bool)
    assert model.scalar_int == scalar_int


def test_model_creation_from_pyobj():
    model = MyModel(
        array_int=arr_int.tolist(),
        array_float=arr_float.tolist(),
        array_bool=arr_bool.tolist(),
        scalar_int=int(scalar_int),
    )

    assert isinstance(model, MyModel)
    assert isinstance(model.array_int, np.ndarray)
    assert isinstance(model.array_float, np.ndarray)
    assert isinstance(model.array_bool, np.ndarray)
    assert isinstance(model.scalar_int, np.int32)
    assert model.array_int.shape == (2, 3)
    assert model.array_float.shape == (1, 3)
    assert model.array_bool.shape == (1, 1, 3)

    assert np.array_equal(model.array_int, arr_int)
    assert np.array_equal(model.array_float, arr_float.reshape(1, 3))
    assert np.array_equal(model.array_bool, arr_bool)
    assert model.scalar_int == scalar_int


def test_json_base64_rountrip():
    model = MyModel(
        array_int=arr_int,
        array_float=arr_float,
        array_bool=arr_bool,
        scalar_int=scalar_int,
    )
    serialized = model.model_dump_json(context={"array_encoding": "base64"})

    assert isinstance(serialized, str)

    try:
        json.loads(serialized)
    except json.JSONDecodeError as exc:
        raise AssertionError("Invalid JSON") from exc

    roundtrip = MyModel.model_validate_json(serialized)

    for field in model.model_fields:
        assert np.array_equal(getattr(roundtrip, field), getattr(model, field))


@pytest.mark.parametrize("encoding", ["base64", "json"])
def test_empty_array_roundtrip(encoding):
    """A zero-length array round-trips.

    Regression: a polymorphic (None) axis once required each dimension to be > 0,
    so an empty array failed validation (an empty base64 buffer surfaced as a
    misleading 'non-numeric' error).
    """

    class EmptyModel(BaseModel):
        data: Array[(None,), Float64]

    model = EmptyModel(data=np.empty((0,), dtype=np.float64))
    serialized = model.model_dump_json(context={"array_encoding": encoding})
    roundtrip = EmptyModel.model_validate_json(serialized)
    assert roundtrip.data.shape == (0,)


@pytest.mark.parametrize("encoding", ["base64", "binref"])
def test_non_native_byte_order_roundtrip(encoding, tmp_path):
    class AnyDtypeModel(BaseModel):
        data: Array[(None,), None]

    arr = np.array([1, 2, 3], dtype=">i4")
    serialized = AnyDtypeModel(data=arr).model_dump_json(
        context={"array_encoding": encoding, "base_dir": tmp_path}
    )
    roundtrip = AnyDtypeModel.model_validate_json(
        serialized, context={"base_dir": tmp_path}
    )
    np.testing.assert_array_equal(roundtrip.data, arr)


def test_json_binref_roundtrip(tmpdir):
    dumpdir = Path(tmpdir) / "dumpdir"
    model = MyModel(
        array_int=np.array([[1, 2, 3], [4, 5, 6]]),  # 48 bytes
        array_float=np.array([[1.0, 2.0, 3.0]]),  # 28 bytes
        array_bool=np.array([True, False, True]).reshape(1, 1, 3),  # 3 bytes
        scalar_int=np.int32(42),  # 4 bytes
    )
    serialized = model.model_dump_json(
        context={
            "array_encoding": "binref",
            "base_dir": dumpdir,
            # set file size so that arr_int will be written to one buffer
            # and the remaining arrays to a second buffer
            "max_file_size": 40,
        }
    )

    assert isinstance(serialized, str)
    assert len(list(dumpdir.glob("*.bin"))) == 2

    try:
        json.loads(serialized)
    except json.JSONDecodeError as exc:
        raise AssertionError("Invalid JSON") from exc

    # standard round-trip
    roundtrip = MyModel.model_validate_json(serialized, context={"base_dir": dumpdir})
    for field in model.model_fields:
        assert np.array_equal(getattr(roundtrip, field), getattr(model, field))

    # move all binary files to a different directory and try to load
    # making sure that they contain paths relative to the passed base_dir
    movedir = dumpdir.parent / "movedir"
    dumpdir.rename(movedir)
    roundtrip = MyModel.model_validate_json(serialized, context={"base_dir": movedir})
    for field in model.model_fields:
        assert np.array_equal(getattr(roundtrip, field), getattr(model, field))

    # when we don't supply a base_dir, we default to the current working directory
    # which is not where the files are, so we expect an error
    with pytest.raises(ValidationError, match="No such file or directory"):
        model.model_validate_json(serialized)


def test_python_dump_array_encoding():
    model = MyModel(
        array_int=arr_int,
        array_float=arr_float,
        array_bool=arr_bool,
        scalar_int=scalar_int,
    )
    serialized = model.model_dump()
    assert isinstance(serialized["array_int"], np.ndarray)
    assert np.array_equal(serialized["array_int"], arr_int)


def test_python_roundtrip():
    model = MyModel(
        array_int=arr_int,
        array_float=arr_float,
        array_bool=arr_bool,
        scalar_int=scalar_int,
    )
    serialized = model.model_dump()
    roundtrip = MyModel.model_validate(serialized)

    for field in model.model_fields:
        assert np.array_equal(getattr(roundtrip, field), getattr(model, field))


def test_model_from_json(tmpdir):
    payload = {
        "array_int": {
            "shape": [2, 3],
            "dtype": "int64",
            "data": {
                "buffer": base64.b64encode(arr_int.tobytes()).decode(),
                "encoding": "base64",
            },
            # we include a 'object_type' field in all serializations.
            # for backwards compatibility this field is not required, but if
            # given must be Literal["array"].
            "object_type": "array",
        },
        "array_float": {
            "shape": [1, 3],
            "dtype": "float64",
            "data": {
                "buffer": arr_float.flatten().tolist(),
                "encoding": "json",
            },
        },
        "array_bool": {
            "shape": [1, 1, 3],
            "dtype": "bool",
            "data": {
                "buffer": str(
                    tmpdir / "data.bin"
                ),  # test without offset and absolute path
                "encoding": "binref",
            },
        },
        "scalar_int": {
            "shape": [],
            "dtype": "int32",
            "data": {
                "buffer": "data.bin:3",  # test with offset and relative path
                "encoding": "binref",
            },
        },
    }
    with open(tmpdir / "data.bin", "wb") as fi:
        fi.write(arr_bool.tobytes())
        fi.write(scalar_int.tobytes())
    payload_json = json.dumps(payload)

    model = MyModel.model_validate_json(
        payload_json, context={"base_dir": Path(tmpdir)}
    )
    ref_model = MyModel(
        array_int=arr_int,
        array_float=arr_float,
        array_bool=arr_bool,
        scalar_int=scalar_int,
    )

    for field in ref_model.model_fields:
        assert np.array_equal(getattr(model, field), getattr(ref_model, field))


@pytest.mark.parametrize("mode", ["validation", "serialization"])
def test_json_schema(mode):
    """Test that array JSON schemas produce valid payloads."""
    schema = MyModel.model_json_schema(mode=mode)

    payload = schema_tree._example(schema_tree.parse(schema))

    try:
        MyModel.model_validate_json(json.dumps(payload))
    except Exception as exc:
        raise AssertionError("Failed to validate generated payload") from exc


def test_json_schema_flags_and_typenames():
    schema = MyModel.model_json_schema()

    def _maybe_resolve_ref(subschema):
        # types may be inlined or referenced
        if "$ref" in subschema:
            ref = subschema["$ref"]
            assert ref.startswith("#/$defs/")
            return schema["$defs"][ref.split("/")[-1]]
        return subschema

    array_int_def = _maybe_resolve_ref(schema["properties"]["array_int"])
    assert array_int_def["array_flags"] == []

    array_float_def = _maybe_resolve_ref(schema["properties"]["array_float"])
    assert array_float_def["array_flags"] == ["DIFFERENTIABLE"]

    array_bool_def = _maybe_resolve_ref(schema["properties"]["array_bool"])
    assert array_bool_def["array_flags"] == []

    scalar_int_def = _maybe_resolve_ref(schema["properties"]["scalar_int"])
    assert scalar_int_def["array_flags"] == ["DIFFERENTIABLE"]

    assert array_int_def["array_dtype"] == "int64"
    assert array_float_def["array_dtype"] == "float64"
    assert array_bool_def["array_dtype"] == "bool"
    assert scalar_int_def["array_dtype"] == "int32"


@pytest.mark.parametrize("dtype", ["float32", "float64", "int32", "complex64", None])
def test_json_schema_array_dtype(dtype):
    """The declared dtype is exposed, since the accepted-dtype enum cannot identify it.

    A Float32 and a Float64 field accept the same dtypes, and a field with no
    declared dtype accepts every dtype.
    """
    schema = get_array_model(Ellipsis, dtype, []).model_json_schema()
    assert schema["array_dtype"] == dtype


def test_lazy_sequence_array(tmpdir):
    class MyLazyModel(BaseModel):
        array_int_seq: LazySequence[Array[(2, 3), Int64]]

    # Test with in-memory arrays
    model = MyLazyModel(array_int_seq=[arr_int, arr_int])
    assert len(model.array_int_seq) == 2

    for arr in model.array_int_seq:
        assert np.array_equal(arr, arr_int)
        assert arr.shape == (2, 3)
        assert arr.dtype == np.int64

    # Test with files
    encoded_array = {
        "object_type": "array",
        "shape": [2, 3],
        "dtype": "int64",
        "data": {
            "buffer": base64.b64encode(arr_int.tobytes()).decode(),
            "encoding": "base64",
        },
    }

    with open(tmpdir / "inputs_1.json", "w") as f:
        json.dump(encoded_array, f)

    with open(tmpdir / "inputs_2.json", "w") as f:
        json.dump(encoded_array, f)

    model = MyLazyModel(array_int_seq=f"@{tmpdir / 'inputs_*.json'}")
    assert len(model.array_int_seq) == 2
    for arr in model.array_int_seq:
        assert np.array_equal(arr, arr_int)
        assert arr.shape == (2, 3)
        assert arr.dtype == np.int64

    # Test with a file that violates the wrapped schema
    with open(tmpdir / "inputs_3.json", "w") as f:
        json.dump(
            {
                "object_type": "array",
                "shape": [2, 3],
                "dtype": "int64",
                "data": {"buffer": "not a valid buffer", "encoding": "base64"},
            },
            f,
        )

    model = MyLazyModel(array_int_seq=f"@{tmpdir / 'inputs_*.json'}")
    assert len(model.array_int_seq) == 3
    assert np.array_equal(model.array_int_seq[0], arr_int)

    with pytest.raises(ValidationError):
        model.array_int_seq[2]

    # Test serialization
    model = MyLazyModel(array_int_seq=[arr_int, arr_int])
    dumped = model.model_dump(context={"array_encoding": "base64"}, mode="json")
    assert dumped == {"array_int_seq": [encoded_array, encoded_array]}

    dumped = model.model_dump(mode="python")
    assert np.array_equal(dumped["array_int_seq"][0], arr_int)
    assert np.array_equal(dumped["array_int_seq"][1], arr_int)


def test_lazy_sequence_pyobj(tmpdir):
    class MyLazyModel(BaseModel):
        py_seq: LazySequence[tuple[str, int]]

    test_seq = [("a", 1), ("b", 2)]
    model = MyLazyModel(py_seq=test_seq)
    assert list(model.py_seq) == test_seq

    dumped = model.model_dump()
    assert dumped["py_seq"] == test_seq

    # Test with files
    with open(tmpdir / "inputs_1.json", "w") as f:
        json.dump(test_seq[0], f)

    with open(tmpdir / "inputs_2.json", "w") as f:
        json.dump(test_seq[1], f)

    model = MyLazyModel(py_seq=f"@{tmpdir / 'inputs_*.json'}")

    assert list(model.py_seq) == test_seq

    # Test with a file that violates the wrapped schema
    with open(tmpdir / "inputs_3.json", "w") as f:
        json.dump({"key": "value"}, f)

    model = MyLazyModel(py_seq=f"@{tmpdir / 'inputs_*.json'}")
    assert len(model.py_seq) == 3
    assert model.py_seq[0] == test_seq[0]

    with pytest.raises(ValidationError):
        model.py_seq[2]


def test_lazy_sequence_remote_glob():
    import fsspec

    class MyLazyModel(BaseModel):
        py_seq: LazySequence[tuple[str, int]]

    test_seq = [("a", 1), ("b", 2)]
    fs = fsspec.filesystem("memory")
    fs.pipe(
        {
            f"/lazy/inputs_{i}.json": json.dumps(v).encode()
            for i, v in enumerate(test_seq)
        }
    )
    try:
        model = MyLazyModel(py_seq="@memory://lazy/inputs_*.json")
        assert list(model.py_seq) == test_seq
    finally:
        fs.rm("/lazy", recursive=True)


def test_lazy_sequence_remote_glob_relative_binref(tmpdir):
    import fsspec

    class MyLazyModel(BaseModel):
        array_int_seq: LazySequence[Array[(2, 3), Int64]]

    encoded_array = {
        "object_type": "array",
        "shape": [2, 3],
        "dtype": "int64",
        "data": {"buffer": "inputs_0.bin:0", "encoding": "binref"},
    }
    item_dir = tmpdir.mkdir("items")
    (item_dir / "inputs_0.bin").write_binary(arr_int.tobytes())
    (item_dir / "inputs_0.json").write(json.dumps(encoded_array))
    model = MyLazyModel(array_int_seq=f"@file://{item_dir}/inputs_*.json")
    assert np.array_equal(model.array_int_seq[0], arr_int)

    fs = fsspec.filesystem("memory")
    fs.pipe(
        {
            "/lazy/items/inputs_0.json": json.dumps(encoded_array).encode(),
            "/lazy/items/inputs_0.bin": arr_int.tobytes(),
        }
    )
    try:
        model = MyLazyModel(array_int_seq="@memory://lazy/items/inputs_*.json")
        assert np.array_equal(model.array_int_seq[0], arr_int)
    finally:
        fs.rm("/lazy", recursive=True)


def test_lazy_sequence_json_schema():
    class MyLazyModel(BaseModel):
        array_int_seq: LazySequence[Array[(2, 3), Int64]]

    schema = MyLazyModel.model_json_schema()

    allowed_types = schema["properties"]["array_int_seq"]["anyOf"]
    assert len(allowed_types) == 2
    assert allowed_types[0]["type"] == "array"
    assert allowed_types[1]["type"] == "string"


def test_dtype_casting():
    json_payload_str = MyModel(
        array_int=arr_int,
        array_float=arr_float,
        array_bool=arr_bool,
        scalar_int=scalar_int,
    ).model_dump_json()

    # Base case: proper int data (should work fine)
    json_payload = json.loads(json_payload_str)
    json_payload["array_int"]["data"] = {
        "buffer": arr_int.flatten().tolist(),
        "encoding": "json",
    }
    res = MyModel.model_validate(json_payload)
    assert np.array_equal(res.array_int, arr_int)

    # Case 1: floats in JSON array w/o fractional parts (should work fine)
    json_payload = json.loads(json_payload_str)
    json_payload["array_int"]["data"] = {
        "buffer": arr_int.astype(float).flatten().tolist(),
        "encoding": "json",
    }
    res = MyModel.model_validate(json_payload)
    assert np.array_equal(res.array_int, arr_int)

    # Case 2: floats in JSON array w/ fractional parts (should raise)
    json_payload = json.loads(json_payload_str)
    json_payload["array_int"]["data"] = {
        "buffer": (arr_int.astype(float) + 1e-6).flatten().tolist(),
        "encoding": "json",
    }
    with pytest.raises(ValidationError, match=r"Expected integer data.*floating point"):
        MyModel.model_validate(json_payload)

    # Case 3: pass NumPy array directly (should work fine)
    json_payload = json.loads(json_payload_str)
    json_payload["array_int"] = arr_int
    res = MyModel.model_validate(json_payload)
    assert np.array_equal(res.array_int, arr_int)

    # Case 4: pass NumPy array with incompatible dtype (should raise)
    json_payload = json.loads(json_payload_str)
    json_payload["array_int"] = arr_int.astype(np.float32)
    with pytest.raises(ValidationError, match="cannot be safely cast"):
        MyModel.model_validate(json_payload)

    # Case 5: pass JSON data directly (should work fine)
    json_payload = json.loads(json_payload_str)
    json_payload["array_int"] = arr_int.tolist()
    res = MyModel.model_validate(json_payload)
    assert np.array_equal(res.array_int, arr_int)

    # Case 6: pass JSON data with incompatible dtype (should raise)
    json_payload = json.loads(json_payload_str)
    json_payload["array_int"] = arr_int.astype(np.float32).tolist()
    with pytest.raises(ValidationError, match="cannot be safely cast"):
        MyModel.model_validate(json_payload)

    # Case 7: Pass non-numeric data (should raise)
    json_payload = json.loads(json_payload_str)
    json_payload["array_int"] = ["a", "b", "c"]
    with pytest.raises(
        ValidationError, match="Could not parse value as a numeric array"
    ):
        MyModel.model_validate(json_payload)

    # Case 8: Pass non-numeric Python object (should raise)
    json_payload = json.loads(json_payload_str)
    json_payload["array_int"] = object()
    with pytest.raises(
        ValidationError, match="Could not parse value as a numeric array"
    ):
        MyModel.model_validate(json_payload)

    # Case 9: abstract aval with a castable dtype (should work fine)
    aval = MyAbstractModel.model_validate(
        {"array_int": {"shape": [2, 3], "dtype": "int32"}}
    )
    assert aval.array_int.dtype == "int64"

    # Case 10: abstract aval with an incompatible dtype (should raise)
    with pytest.raises(ValidationError, match="cannot be safely cast"):
        MyAbstractModel.model_validate(
            {"array_int": {"shape": [2, 3], "dtype": "float32"}}
        )


def test_narrowing_casts_must_preserve_values():
    class Narrow(BaseModel):
        i8: Array[(None,), Int8]
        f32: Array[(None,), Float32]

    def json_array(dtype, buffer):
        return {
            "object_type": "array",
            "shape": [len(buffer)],
            "dtype": dtype,
            "data": {"buffer": buffer, "encoding": "json"},
        }

    # Narrowing is fine as long as the values survive it: precision loss and
    # non-finite values passing through are not errors.
    res = Narrow.model_validate(
        {"i8": [1, -2, 127], "f32": [0.1, 1e30, float("inf"), float("nan")]}
    )
    assert res.i8.dtype == np.int8 and res.i8.tolist() == [1, -2, 127]
    assert res.f32.dtype == np.float32 and res.f32[0] == np.float32(0.1)
    assert np.isinf(res.f32[2]) and np.isnan(res.f32[3])

    res = Narrow.model_validate(
        {"i8": json_array("int8", [1.0, -2.0]), "f32": json_array("float32", [1e30])}
    )
    assert res.i8.tolist() == [1, -2]

    # Values that wrap or overflow are rejected instead of silently changed,
    # on both the Python and the JSON-encoded path.
    for bad in (
        {"i8": [300], "f32": [0.0]},
        {"i8": np.array([300]), "f32": [0.0]},
        {"i8": [-129], "f32": [0.0]},
        {"i8": [0], "f32": [1e40]},
        {"i8": json_array("int8", [300]), "f32": [0.0]},
        {"i8": json_array("int8", [-129.0]), "f32": [0.0]},
        {"i8": [0], "f32": json_array("float32", [1e40])},
    ):
        with pytest.raises(ValidationError, match="do not fit into dtype"):
            Narrow.model_validate(bad)


def test_unsigned_field_accepts_signed_integers():
    """A JSON number arrives as int64, which an unsigned field has to take."""

    class Unsigned(BaseModel):
        u8: Array[(None,), UInt8]

    def json_array(dtype, buffer):
        return {
            "object_type": "array",
            "shape": [len(buffer)],
            "dtype": dtype,
            "data": {"buffer": buffer, "encoding": "json"},
        }

    assert Unsigned.model_validate({"u8": [1, 2, 255]}).u8.tolist() == [1, 2, 255]
    assert Unsigned.model_validate({"u8": np.array([7])}).u8.tolist() == [7]
    assert Unsigned.model_validate({"u8": json_array("int64", [7])}).u8.tolist() == [7]

    for bad in ({"u8": [-1]}, {"u8": [256]}, {"u8": json_array("int64", [-1])}):
        with pytest.raises(ValidationError, match="do not fit into dtype"):
            Unsigned.model_validate(bad)


def test_out_of_range_error_survives_json():
    """A complex value in the error context must not break the 422 response.

    FastAPI encodes the error context to build the response body, and cannot
    encode a Python complex, so an overflow here used to surface as a 500.
    """

    class Complex(BaseModel):
        c64: Array[(None,), Complex64]

    for bad in (
        {"c64": np.array([1e40 + 0j])},
        {
            "c64": {
                "object_type": "array",
                "shape": [1],
                "dtype": "complex128",
                "data": {"buffer": [1e40], "encoding": "json"},
            }
        },
    ):
        with pytest.raises(ValidationError, match="do not fit into dtype") as exc:
            Complex.model_validate(bad)
        context = [error["ctx"] for error in exc.value.errors(include_url=False)]
        assert json.dumps(context)


def test_strict_types():
    """strict_types rejects same-kind casting, accepts exact match."""
    # Rejects castable dtype (int32 -> int64)
    with pytest.raises(ValidationError, match="strict_types=True, no casting"):
        MyModel.model_validate(
            {
                "array_int": np.array([[1, 2, 3], [4, 5, 6]], dtype=np.int32),
                "array_float": arr_float,
                "array_bool": arr_bool,
                "scalar_int": scalar_int,
            },
            context={"strict_types": True},
        )

    # Also rejects via JSON-encoded path
    json_payload = json.loads(
        MyModel(
            array_int=arr_int,
            array_float=arr_float,
            array_bool=arr_bool,
            scalar_int=scalar_int,
        ).model_dump_json()
    )
    json_payload["array_int"]["dtype"] = "int32"
    with pytest.raises(ValidationError, match="strict_types=True, no casting"):
        MyModel.model_validate(json_payload, context={"strict_types": True})

    # Also rejects abstract avals, which carry no data
    with pytest.raises(ValidationError, match="strict_types=True, no casting"):
        MyAbstractModel.model_validate(
            {"array_int": {"shape": [2, 3], "dtype": "int32"}},
            context={"strict_types": True},
        )

    # Exact dtypes pass
    model = MyModel.model_validate(
        {
            "array_int": arr_int,
            "array_float": arr_float,
            "array_bool": arr_bool,
            "scalar_int": scalar_int,
        },
        context={"strict_types": True},
    )
    assert np.array_equal(model.array_int, arr_int)


@pytest.mark.parametrize(
    "annotation, arr, expected_msg",
    [
        (
            Array[(None,), Float32],
            np.ones((2, 2), dtype=np.float32),
            "Array has wrong number of dimensions: got 2D, expected 1D",
        ),
        (
            Array[(3,), Float32],
            np.ones(4, dtype=np.float32),
            "Array shape (4,) is incompatible with expected shape (3,)",
        ),
        (
            Array[(None,), Int32],
            np.ones(4, dtype=np.float32),
            "Array dtype 'float32' cannot be safely cast to 'int32'",
        ),
    ],
)
def test_encoded_array_mismatch_is_reported(annotation, arr, expected_msg):
    """Shape and dtype errors of an encoded array name the actual problem."""

    class OneArray(BaseModel):
        x: annotation

    encoded = {
        "object_type": "array",
        "shape": list(arr.shape),
        "dtype": str(arr.dtype),
        "data": {
            "buffer": base64.b64encode(arr.tobytes()).decode(),
            "encoding": "base64",
        },
    }
    with pytest.raises(ValidationError) as excinfo:
        OneArray.model_validate({"x": encoded})
    assert [e["msg"] for e in excinfo.value.errors()] == [expected_msg]


@pytest.mark.parametrize(
    "annotation,shape",
    [
        (Array[(None,), Float32], [3]),
        (Array[(), Float32], []),
        (Array[..., Float32], [2, 2]),
        (Array[(3,), Float32], [1]),
    ],
)
@pytest.mark.parametrize(
    "data,expected_msg",
    [
        (None, "Invalid encoded array (data: Field required)"),
        (
            {"buffer": "!!!", "encoding": "base64"},
            "Failed to decode array buffer (base64 encoding): Non-base64 digit found",
        ),
        (
            {"buffer": base64.b64encode(b"ab").decode(), "encoding": "base64"},
            "Failed to decode array buffer (base64 encoding): buffer size must be a multiple of element size",
        ),
    ],
)
def test_malformed_encoded_array_is_reported(annotation, shape, data, expected_msg):
    """A malformed encoded array is reported as such, even if its shape and dtype are valid."""

    class OneArray(BaseModel):
        x: annotation

    encoded = {"object_type": "array", "shape": shape, "dtype": "float32"}
    if data is not None:
        encoded["data"] = data
    with pytest.raises(ValidationError) as excinfo:
        OneArray.model_validate({"x": encoded})
    assert [e["msg"] for e in excinfo.value.errors()] == [expected_msg]


def test_strict_shapes():
    """strict_shapes rejects broadcasting, accepts exact match and polymorphic dims."""

    class BroadcastModel(BaseModel):
        arr: Array[(2, 3), Int64]

    # Rejects broadcastable shape (1, 3) -> (2, 3)
    with pytest.raises(ValidationError, match="strict_shapes=True, no broadcasting"):
        BroadcastModel.model_validate(
            {"arr": np.array([[1, 2, 3]], dtype=np.int64)},
            context={"strict_shapes": True},
        )

    # Also rejects via JSON-encoded path
    json_payload = {
        "arr": {
            "object_type": "array",
            "shape": [1, 3],
            "dtype": "int64",
            "data": {"buffer": [1, 2, 3], "encoding": "json"},
        }
    }
    with pytest.raises(ValidationError, match="strict_shapes=True, no broadcasting"):
        BroadcastModel.model_validate(json_payload, context={"strict_shapes": True})

    # Exact shapes pass
    model = MyModel.model_validate(
        {
            "array_int": arr_int,
            "array_float": arr_float,
            "array_bool": arr_bool,
            "scalar_int": scalar_int,
        },
        context={"strict_shapes": True},
    )
    assert model.array_int.shape == (2, 3)

    # Polymorphic dims (None) are unaffected — (2, 3) matches (None, 3)
    model = MyModel.model_validate(
        {
            "array_int": arr_int,
            "array_float": np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]),
            "array_bool": arr_bool,
            "scalar_int": scalar_int,
        },
        context={"strict_shapes": True},
    )
    assert model.array_float.shape == (2, 3)
