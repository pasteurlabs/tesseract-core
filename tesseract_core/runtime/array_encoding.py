# Copyright 2025 Pasteur Labs. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

import os
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Annotated, Any, Literal, TypeAlias, TypedDict, get_args
from uuid import uuid4

import lz4.frame
import numpy as np
import pybase64
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    NonNegativeInt,
    StrictStr,
    ValidationInfo,
    create_model,
)
from pydantic_core import PydanticCustomError

from tesseract_core.runtime.device_transport import (
    available_transports,
    get_transport,
)
from tesseract_core.runtime.file_interactions import (
    available_gpu_transports,
    compression_type,
    get_filesize,
    is_absolute_path,
    is_url,
    join_paths,
    read_from_path,
    write_to_path,
)

AllowedDtypes = Literal[
    "float16",
    "float32",
    "float64",
    "int8",
    "int16",
    "int32",
    "int64",
    "bool",
    "uint8",
    "uint16",
    "uint32",
    "uint64",
    "complex64",
    "complex128",
]
ALLOWED_DTYPE_NAMES: tuple[str, ...] = get_args(AllowedDtypes)

GPUArray: TypeAlias = Any  # Placeholder for GPU array types (e.g., CuPy, PyTorch, etc.)
EllipsisType: TypeAlias = type(Ellipsis)
ArrayLike: TypeAlias = np.ndarray | np.number | np.bool_
ShapeType: TypeAlias = tuple[int | None, ...] | EllipsisType


class ArrayDict(TypedDict):
    """TypedDict for the JSON representation of an encoded array."""

    object_type: str
    shape: Sequence[int]
    dtype: str
    data: dict[str, Any]


MAX_BINREF_BUFFER_SIZE = 100 * 1024 * 1024  # 100 MB


def _compress(data: bytes, compression: str | None) -> bytes:
    if compression is None:
        return data
    if compression == "lz4":
        return lz4.frame.compress(data)
    raise ValueError(f"Unknown compression: {compression}")


def _decompress(data: bytes, compression: str | None) -> bytes:
    if compression is None:
        return data
    if compression == "lz4":
        return lz4.frame.decompress(data)
    raise ValueError(f"Unknown compression: {compression}")


# Base classes for the different array encodings
# The actual models are created dynamically based on the expected shape and dtype by get_array_model


class Base64ArrayData(BaseModel):
    """Data structure for base64 encoded binary buffers."""

    buffer: Annotated[
        StrictStr,
        Field(
            description="Base64 encoded binary buffer",
            examples=["<base64 encoded string>"],
        ),
    ]
    encoding: Literal["base64"]
    compression: compression_type | None = None
    model_config = ConfigDict(extra="forbid")


class BinrefArrayData(BaseModel):
    """Data structure that dumps array data to binary file.

    The buffer field format is ``<path>[:<offset>[:<compressed_size>]]``.
    When compression is set, the buffer must include ``:<compressed_size>``
    so readers know how many compressed bytes to read.
    """

    buffer: StrictStr = Field(pattern=r"^.+?(\:\d+(\:\d+)?)?$")
    encoding: Literal["binref"]
    compression: compression_type | None = None

    model_config = ConfigDict(extra="forbid")


class JsonArrayData(BaseModel):
    """Data structure for json buffers (list of decimal numbers)."""

    buffer: JsonValue
    encoding: Literal["json"]
    compression: None = None

    model_config = ConfigDict(extra="forbid")


class CudaIpcArrayData(BaseModel):
    """Data structure for CUDA IPC shared GPU memory handles.

    The buffer field packs all four components as
    ``<device>:<handle>:<storage_offset>:<storage_size>``, where:

    - ``device`` is the UUID of the CUDA device the memory lives on,
    - ``handle`` is the base64-encoded 64-byte cudaIpcMemHandle_t (its base64
      alphabet never contains ``:``, so it is safe as a field delimiter), or
      empty for an empty array, which has no memory to share,
    - ``storage_offset`` is the byte offset within the cudaMalloc allocation,
    - ``storage_size`` is the total size in bytes of the cudaMalloc allocation.

    This is only the JSON *schema* for the encoding; all the CUDA runtime
    machinery that produces and consumes it lives in
    :mod:`tesseract_core.runtime.cuda.ipc`.
    """

    buffer: StrictStr = Field(
        pattern=(
            r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"
            r":[A-Za-z0-9+/=]*:\d+:\d+$"
        ),
        description="Packed CUDA IPC descriptor: <device>:<handle>:<storage_offset>:<storage_size>",
    )
    encoding: Literal["cuda_ipc"]
    compression: None = None

    model_config = ConfigDict(extra="forbid")


class NixlArrayData(BaseModel):
    """Data structure for a NIXL GPU transfer descriptor.

    The buffer field packs ``<agent_name>:<agent_metadata>:<address>:<device>``,
    holding the name and base64-encoded metadata of the producer's NIXL agent,
    then the device address and producer-side device ordinal of the array's
    registered bytes. All four are empty for an empty array. Neither the agent
    name nor the base64 alphabet contains ``:``, so it is safe as a delimiter.

    The encoding is produced and consumed in :mod:`tesseract_core.runtime.cuda.nixl`.
    """

    buffer: StrictStr = Field(
        pattern=r"^([A-Za-z0-9_.-]+:[A-Za-z0-9+/=]+:\d+:\d+|:::)$",
        description=(
            "Packed NIXL descriptor: <agent_name>:<agent_metadata>:<address>:<device>"
        ),
    )
    encoding: Literal["nixl"]
    compression: None = None

    model_config = ConfigDict(extra="forbid")


class EncodedArrayModel(BaseModel):
    """Base class for general encoded arrays.

    Allowed values for shape and dtype are enforced by subclasses.
    """

    object_type: Literal["array"]
    shape: tuple[NonNegativeInt, ...]
    dtype: AllowedDtypes
    data: (
        BinrefArrayData
        | Base64ArrayData
        | JsonArrayData
        | CudaIpcArrayData
        | NixlArrayData
    )
    model_config = ConfigDict(extra="forbid")


def _castable(src_dtype: Any, expected_dtype: str) -> bool:
    """Whether *src_dtype* can reach *expected_dtype* without losing a value.

    NumPy counts signed to unsigned as a change of kind, but the only thing
    such a cast can lose is a value the target cannot hold, and
    :func:`_astype_checked` refuses those.
    """
    if np.can_cast(src_dtype, expected_dtype, casting="same_kind"):
        return True
    return np.issubdtype(np.dtype(src_dtype), np.integer) and np.issubdtype(
        np.dtype(expected_dtype), np.integer
    )


def get_array_model(
    expected_shape: ShapeType, expected_dtype: str | None, flags: Sequence[str]
) -> type[EncodedArrayModel]:
    """Create a Pydantic model for an encoded array that does validation on the given expected shape and dtype."""
    if expected_dtype is None:
        dtype_type = AllowedDtypes
    else:
        # Only allow dtypes that can be cast to the expected dtype
        subdtypes = [
            dtype for dtype in ALLOWED_DTYPE_NAMES if _castable(dtype, expected_dtype)
        ]
        dtype_type = Literal[tuple(subdtypes)]

    shape_kwargs = {}

    # Only allow shapes that can be broadcasted to the expected shape
    if expected_shape is Ellipsis:
        # No shape check
        shape_type = tuple[int, ...]
    else:
        # There are 3 cases for each dimension `n`:
        # - n=None: polymorphic dimension, can be any non-negative int (0 allowed,
        #   so empty arrays are valid)
        # - n=1: fixed dimension, must be 1
        # - n=N: fixed dimension, must be N or 1 (triggers broadcasting to N)
        # Example: expected_shape=(None, 1, 3) -> allowed_vals=tuple[NonNegativeInt, Literal[1], Literal[1, 3]]
        allowed_vals = []
        for dim in expected_shape:
            if dim is None:
                allowed_vals.append(NonNegativeInt)
            elif dim == 1:
                allowed_vals.append(Literal[1])
            else:
                allowed_vals.append(Literal[1, dim])

        if not allowed_vals:
            # Scalar -> require empty tuple
            shape_type = tuple[int, ...]

        shape_type = tuple[tuple(allowed_vals)]
        shape_kwargs.update(
            examples=([1 if s is None else s for s in expected_shape],),
            # Dimensionality must match exactly
            min_length=len(expected_shape),
            max_length=len(expected_shape),
        )

    # Add flags and the declared dtype to the model config.
    config = EncodedArrayModel.model_config
    config["json_schema_extra"] = {"array_flags": flags, "array_dtype": expected_dtype}

    fields = {
        "object_type": (
            Literal["array"],
            Field(
                description="Indicates that this dict can be parsed to an array.",
                default="array",
            ),
        ),
        "shape": (
            shape_type,
            Field(
                description="Shape of the array",
                **shape_kwargs,
            ),
        ),
        "dtype": (
            dtype_type,
            Field(
                description="Data type of the array",
                examples=[expected_dtype or "float64"],
            ),
        ),
        # Choose the appropriate data structure based on the encoding
        "data": (
            BinrefArrayData
            | Base64ArrayData
            | JsonArrayData
            | CudaIpcArrayData
            | NixlArrayData,
            Field(discriminator="encoding"),
        ),
        "model_config": (ConfigDict, config),
    }

    if expected_shape is Ellipsis:
        readable_shape = "anyrank"
    elif not expected_shape:
        readable_shape = "scalar"
    else:
        readable_shape = "_".join(
            str(s) if s is not None else "any" for s in expected_shape
        )

    readable_flags = "_".join(flags) if flags else "noflags"

    out = create_model(
        f"EncodedArrayModel__{readable_shape}__{expected_dtype}__{readable_flags}",
        **fields,
        __base__=EncodedArrayModel,
    )
    return out


def _fast_tobytes(arr: ArrayLike) -> bytes:
    """Convert a NumPy array to bytes without copying if possible."""
    return np.ascontiguousarray(arr, dtype=arr.dtype.newbyteorder("=")).data


def dump_binref_arraydict(
    arr: ArrayLike,
    base_dir: Path | str,
    subdir: Path | str | None,
    current_binref_uuid: str,
    max_file_size: int = MAX_BINREF_BUFFER_SIZE,
    compression: str | None = None,
) -> tuple[ArrayDict, str]:
    """Dump array to json+binref encoded array dict."""
    target_name = f"{current_binref_uuid}.bin"
    if subdir is not None:
        target_name = join_paths(subdir, target_name)
    target_path = join_paths(base_dir, target_name)

    current_size = get_filesize(target_path)

    # if the current buffer is too large, use a new one
    if current_size > max_file_size:
        current_size = 0
        current_binref_uuid = str(uuid4())
        target_name = f"{current_binref_uuid}.bin"
        if subdir is not None:
            target_name = join_paths(subdir, target_name)
        target_path = join_paths(base_dir, target_name)

    blob = _compress(_fast_tobytes(arr), compression)
    write_to_path(blob, target_path, append=True)
    offset = current_size

    if compression is not None:
        data = {
            "buffer": f"{target_name}:{offset}:{len(blob)}",
            "encoding": "binref",
            "compression": compression,
        }
    else:
        data = {"buffer": f"{target_name}:{offset}", "encoding": "binref"}
    arraydict = {
        "object_type": "array",
        "shape": list(arr.shape),
        "dtype": arr.dtype.name,
        "data": data,
    }
    return arraydict, current_binref_uuid


def _dump_base64_arraydict(arr: ArrayLike, compression: str | None = None) -> ArrayDict:
    """Dump array to json+base64 encoded array dict (plain dict, no Pydantic models)."""
    blob = _compress(_fast_tobytes(arr), compression)
    data: dict[str, Any] = {
        "buffer": pybase64.b64encode_as_string(blob),
        "encoding": "base64",
    }
    if compression is not None:
        data["compression"] = compression
    return {
        "object_type": "array",
        "shape": list(arr.shape),
        "dtype": arr.dtype.name,
        "data": data,
    }


def _dump_json_arraydict(arr: ArrayLike) -> ArrayDict:
    """Dump array to json encoded array dict (plain dict, no Pydantic models)."""
    return {
        "object_type": "array",
        "shape": list(arr.shape),
        "dtype": arr.dtype.name,
        "data": {"buffer": arr.tolist(), "encoding": "json"},
    }


def _load_base64_arraydict(val: ArrayDict) -> np.ndarray:
    """Load array from json+base64 encoded array dict."""
    buffer = pybase64.b64decode(val["data"]["buffer"], validate=True)
    buffer = _decompress(buffer, val["data"].get("compression"))
    return np.frombuffer(buffer, dtype=val["dtype"]).reshape(val["shape"])


def _read_binref_array(
    full_path: str | Path,
    offset: int,
    num_bytes: int,
    dtype: np.dtype,
    count: int,
) -> np.ndarray:
    """Read an uncompressed binref buffer into an owned, writable array.

    The array owns its data and does not depend on the file afterwards, so the
    backing file may be safely recycled (e.g. by a client-side input write pool
    that reuses buffers across requests) once this returns. The result is
    writable, matching what the caller-facing schema expects for array inputs.
    """
    out = np.empty(count, dtype=dtype)
    with open(full_path, "rb") as f:
        if offset:
            f.seek(offset)
        num_read = f.readinto(memoryview(out).cast("B"))
    if num_read < num_bytes:
        raise ValueError(
            f"Binref buffer {full_path} is too small: expected {num_bytes} bytes "
            f"at offset {offset}, but only {num_read} could be read."
        )
    return out


def load_binref_arraydict(val: ArrayDict, base_dir: str | Path | None) -> np.ndarray:
    """Load array from json+binref encoded array dict."""
    path_match = re.match(
        r"^(?P<path>.+?)(\:(?P<offset>\d+)(\:(?P<compressed_size>\d+))?)?$",
        val["data"]["buffer"],
    )
    if not path_match:
        raise ValueError(
            f"Invalid binref path format: {val['data']['buffer']}. "
            "Expected format is '<path>[:<offset>[:<compressed_size>]]'."
        )
    bufferpath = path_match.group("path")
    if path_match.group("offset") is None:
        offset = 0
    else:
        offset = int(path_match.group("offset"))
    compressed_size_str = path_match.group("compressed_size")

    uses_relative_path = not is_absolute_path(bufferpath) and not is_url(bufferpath)
    if uses_relative_path and base_dir is None:
        raise ValueError(
            "Array data is binref encoded with a relative path but no base_dir is provided. "
            "Invoke the Tesseract with an input / output path set, or make sure that paths are absolute."
        )

    dtype = np.dtype(val["dtype"])
    shape = val["shape"]
    size = 1 if len(shape) == 0 else np.prod(shape)
    num_bytes = int(size * dtype.itemsize)

    compression = val["data"].get("compression")

    if base_dir is not None:
        bufferpath = join_paths(base_dir, bufferpath)

    if compression is None:
        # For uncompressed data on a local filesystem, read directly into an
        # owned array via readinto, avoiding an intermediate bytes copy. The
        # result owns its data, so a client-side input write pool may recycle
        # the backing file after the request. Non-local paths (URLs, object
        # stores) and empty arrays fall back to a plain read.
        if num_bytes > 0 and not is_url(bufferpath) and os.path.isfile(bufferpath):
            count = 1 if len(shape) == 0 else int(size)
            return _read_binref_array(
                bufferpath, offset, num_bytes, dtype, count
            ).reshape(shape)
        buffer = read_from_path(bufferpath, offset=offset, length=num_bytes)
    else:
        if compressed_size_str is None:
            raise ValueError(
                "compressed_size is required in buffer spec when compression is set "
                "(expected format: '<path>:<offset>:<compressed_size>')"
            )
        buffer = _decompress(
            read_from_path(bufferpath, offset=offset, length=int(compressed_size_str)),
            compression,
        )
    return np.frombuffer(buffer, dtype=dtype).reshape(shape)


def _out_of_range(arr: ArrayLike, dtype: str, value: Any) -> PydanticCustomError:
    """Build the error for a value the target dtype cannot hold."""
    return PydanticCustomError(
        "array_value_out_of_range",
        "Array values do not fit into dtype '{expected_dtype}' (e.g. {value})",
        # str(), so the context stays JSON-serializable for a complex value.
        {"expected_dtype": str(np.dtype(dtype)), "value": str(value)},
    )


def _astype_checked(arr: ArrayLike, dtype: str) -> ArrayLike:
    """Cast to ``dtype``, refusing casts that lose a value.

    That is a fractional part dropped on the way to an integer, an integer
    wrapped past the target's range, or a finite float overflowing to inf.
    Only narrowing casts are checked, and each the cheapest way it can be:
    NumPy raises on a float or complex overflow by itself, while an integer
    cast truncates and wraps silently and is caught by inspecting the values.
    """
    if np.can_cast(arr.dtype, dtype, casting="safe"):
        return arr.astype(dtype, copy=False)

    if np.issubdtype(np.dtype(dtype), np.integer):
        if np.issubdtype(arr.dtype, np.floating) and np.any(arr % 1):
            raise PydanticCustomError(
                "array_expected_integer",
                "Expected integer data, but array contains floating point values",
                {},
            )
        if arr.size:
            info = np.iinfo(dtype)
            low, high = arr.min(), arr.max()
            if low < info.min:
                raise _out_of_range(arr, dtype, low)
            if high > info.max:
                raise _out_of_range(arr, dtype, high)
        return arr.astype(dtype, copy=False)

    try:
        with np.errstate(over="raise"):
            return arr.astype(dtype, copy=False)
    except FloatingPointError:
        # Rare, and we are raising anyway, so pay for the scan that names a value.
        with np.errstate(over="ignore"):
            out = arr.astype(dtype, copy=False)
        overflowed = np.isfinite(arr) & ~np.isfinite(out)
        example = arr[overflowed].ravel()[0]
        raise _out_of_range(arr, dtype, example.item()) from None


def resolve_dtype(
    actual_dtype: str,
    expected_dtype: str | None,
    context: dict[str, Any] | None = None,
) -> str:
    """Resolve the dtype a value takes on, without touching the value itself.

    The behavior can be controlled via the ``context`` dict:
    - ``strict_types`` (bool): When True, reject dtypes that don't match the
      expected dtype exactly (no same-kind casting).
    """
    if expected_dtype is None:
        return actual_dtype

    strict_types = (context or {}).get("strict_types", False)

    if strict_types:
        if actual_dtype != expected_dtype:
            raise PydanticCustomError(
                "array_dtype_mismatch",
                "Array dtype '{actual_dtype}' does not match expected dtype '{expected_dtype}' "
                "(strict_types=True, no casting)",
                {
                    "actual_dtype": actual_dtype,
                    "expected_dtype": expected_dtype,
                },
            )
    elif not _castable(actual_dtype, expected_dtype):
        raise PydanticCustomError(
            "array_dtype_mismatch",
            "Array dtype '{actual_dtype}' cannot be safely cast to '{expected_dtype}'",
            {
                "actual_dtype": actual_dtype,
                "expected_dtype": expected_dtype,
            },
        )

    return expected_dtype


def _coerce_shape_dtype(
    arr: ArrayLike,
    expected_shape: ShapeType,
    expected_dtype: str | None,
    context: dict[str, Any] | None = None,
) -> ArrayLike:
    """Coerce the shape and dtype of the passed array to the expected values.

    The behavior can be controlled via the ``context`` dict:

    - ``strict_shapes`` (bool): When True, reject arrays whose shape doesn't
      match the expected shape exactly (no broadcasting of size-1 dims).
    - ``strict_types`` (bool): When True, reject arrays whose dtype doesn't
      match the expected dtype exactly (no same-kind casting).
    """
    # NOTE: When making changes here, be mindful that this function is called on
    # every array validation, and inefficient code here can cause significant performance
    # issues, especially for large arrays. In particular, avoid any operations that copy the
    # array data (like astype or tolist) unless necessary.

    if context is None:
        context = {}

    strict_shapes = context.get("strict_shapes", False)

    if expected_shape is Ellipsis:
        # No shape check
        out_shape = arr.shape
    else:
        if len(arr.shape) != len(expected_shape):
            raise PydanticCustomError(
                "array_dimensionality_mismatch",
                "Array has wrong number of dimensions: got {actual_dims}D, expected {expected_dims}D",
                {
                    "actual_dims": len(arr.shape),
                    "expected_dims": len(expected_shape),
                },
            )

        out_shape = tuple(
            # Polymorphic dims -> keep the passed shape
            arr.shape[i] if expected_shape[i] is None else expected_shape[i]
            for i in range(len(expected_shape))
        )

    if strict_shapes and arr.shape != out_shape:
        raise PydanticCustomError(
            "array_shape_mismatch",
            "Array shape {actual_shape} does not match expected shape {expected_shape} "
            "(strict_shapes=True, no broadcasting)",
            {
                "actual_shape": arr.shape,
                "expected_shape": out_shape,
            },
        )

    # Broadcast the arr to the expected shape and dtype
    try:
        arr = np.broadcast_to(arr, out_shape)
    except ValueError:
        raise PydanticCustomError(
            "array_shape_mismatch",
            "Array shape {actual_shape} is incompatible with expected shape {expected_shape}",
            {
                "actual_shape": arr.shape,
                "expected_shape": out_shape,
            },
        ) from None

    if expected_dtype is not None:
        arr = _astype_checked(
            arr, resolve_dtype(str(arr.dtype), expected_dtype, context)
        )

    check_allowed_dtype(arr.dtype.name)

    if not out_shape:
        # Cast to a scalar type
        return arr.dtype.type(arr)

    return arr


def check_allowed_dtype(dtype_name: str) -> None:
    """Raise a validation error if ``dtype_name`` is not a supported array dtype."""
    if dtype_name not in ALLOWED_DTYPE_NAMES:
        raise PydanticCustomError(
            "array_invalid_dtype",
            "Array has unsupported dtype '{actual_dtype}'; must be one of: "
            "{allowed_dtypes}",
            {
                "actual_dtype": dtype_name,
                "allowed_dtypes": ", ".join(ALLOWED_DTYPE_NAMES),
            },
        )


def check_shape_dtype_no_cast(
    shape: tuple[int, ...],
    dtype_name: str,
    expected_shape: ShapeType,
    expected_dtype: str | None,
    no_cast_reason: str,
) -> None:
    """Check array metadata against the expected shape and dtype, without casting.

    Used for arrays that are passed through unchanged (GPU arrays, on-disk binref
    references). Mirrors :func:`_coerce_shape_dtype` but never broadcasts or
    casts. ``no_cast_reason`` is included in the dtype-mismatch error.
    """
    # Shape: Ellipsis means "no check"; otherwise each dim must match unless the
    # expected dim is None (a polymorphic wildcard).
    if expected_shape is not Ellipsis and (
        len(shape) != len(expected_shape)
        or any(
            exp is not None and got != exp
            for got, exp in zip(shape, expected_shape, strict=False)
        )
    ):
        raise PydanticCustomError(
            "array_shape_mismatch",
            "Array shape {actual_shape} is incompatible with expected "
            "shape {expected_shape}",
            {"actual_shape": shape, "expected_shape": tuple(expected_shape)},
        )

    check_allowed_dtype(dtype_name)

    if expected_dtype is not None and dtype_name != expected_dtype:
        raise PydanticCustomError(
            "array_dtype_mismatch",
            "Array dtype '{actual_dtype}' does not match expected dtype "
            "'{expected_dtype}' ({no_cast_reason})",
            {
                "actual_dtype": dtype_name,
                "expected_dtype": expected_dtype,
                "no_cast_reason": no_cast_reason,
            },
        )


def check_encoded_array_metadata(
    val: Mapping[str, Any],
    expected_shape: ShapeType,
    expected_dtype: str | None,
    context: dict[str, Any] | None = None,
) -> None:
    """Check the shape and dtype an encoded array declares, as if it were decoded.

    Raises the same errors :func:`_coerce_shape_dtype` raises for an array passed
    as a nested list, without touching the array data. Values that are not a
    valid shape or dtype are left for schema validation to report.
    """
    shape = val.get("shape")
    if isinstance(shape, list | tuple) and all(
        isinstance(dim, int) and not isinstance(dim, bool) and dim >= 0 for dim in shape
    ):
        # A zero-strided stand-in with the declared shape, which allocates nothing
        stand_in = np.broadcast_to(np.empty((), dtype=np.uint8), tuple(shape))
        _coerce_shape_dtype(stand_in, expected_shape, None, context)

    dtype = val.get("dtype")
    if isinstance(dtype, str):
        check_allowed_dtype(dtype)
        resolve_dtype(dtype, expected_dtype, context)


def python_to_array(
    val: Any,
    expected_shape: ShapeType,
    expected_dtype: str | None,
    context: dict[str, Any] | None = None,
) -> ArrayLike:
    """Coerce a Python object to a NumPy array of the given shape and dtype.

    Always materialises a host NumPy array. ``context`` carries the validation
    flags consumed by :func:`_coerce_shape_dtype` (e.g. ``strict_shapes`` /
    ``strict_types``). Callers that want to keep a GPU array on-device (e.g. to
    encode it via CUDA IPC) must special-case it *before* calling this -- see
    :func:`validate_python_or_gpu_array` for the input-validation path and
    :func:`encode_array` for serialization.
    """
    val = np.asarray(val, order="C")
    if not np.issubdtype(val.dtype, np.number) and not np.issubdtype(
        val.dtype, np.bool_
    ):
        raise PydanticCustomError(
            "array_non_numeric",
            "Could not parse value as a numeric array (contains non-numeric data)",
            {},
        )
    return _coerce_shape_dtype(val, expected_shape, expected_dtype, context)


def validate_python_or_gpu_array(
    val: Any,
    info: ValidationInfo,
    expected_shape: ShapeType,
    expected_dtype: str | None,
) -> ArrayLike | GPUArray:
    """Validate a Python array-like input, keeping GPU arrays on-device.

    Used as the "load from a Python object" validator. Objects that live in GPU
    memory (exposing ``__cuda_array_interface__``) are validated but returned
    unchanged, so they can later be encoded via CUDA IPC without a host copy;
    coercing them to NumPy here would force a device-to-host transfer (or fail,
    since CuPy refuses implicit conversion). A
    :class:`~tesseract_core.runtime.experimental.BinrefArray` is likewise
    validated from its metadata and returned unchanged. Everything else is
    coerced to a NumPy array via :func:`python_to_array`.
    """
    from tesseract_core.runtime.cuda import arrays as cuda_arrays
    from tesseract_core.runtime.experimental.binref_passthrough import (
        BinrefArray,
        validate_binref_array,
    )

    if isinstance(val, BinrefArray):
        return validate_binref_array(val, expected_shape, expected_dtype)

    if cuda_arrays.has_cuda_array_interface(val):
        return cuda_arrays.validate_cuda_array(val, expected_shape, expected_dtype)

    context = info.context if info.context else {}
    return python_to_array(val, expected_shape, expected_dtype, context)


def decode_array(
    val: EncodedArrayModel,
    info: ValidationInfo,
    expected_shape: ShapeType,
    expected_dtype: str | None,
) -> ArrayLike:
    """Decode an EncodedArrayModel to a NumPy array."""
    from tesseract_core.runtime.config import get_config

    context = info.context if info.context else {}

    try:
        if val.data.encoding == "base64":
            data = _load_base64_arraydict(val.model_dump())

        elif val.data.encoding == "binref":
            base_dir = context.get("base_dir", get_config().input_path)
            subdir = context.get("binref_dir", None)
            if subdir is not None:
                base_dir = join_paths(base_dir, subdir)
            data = load_binref_arraydict(val.model_dump(), base_dir)

        elif val.data.encoding in available_transports():
            if val.data.encoding not in available_gpu_transports():
                raise ValueError(
                    f"GPU transport {val.data.encoding!r} is not enabled on this "
                    f"Tesseract (available: {available_gpu_transports()})"
                )

            # The schema admits any castable dtype, but a GPU array is passed on
            # as is, so check the metadata before mapping the memory
            check_shape_dtype_no_cast(
                tuple(val.shape),
                val.dtype,
                expected_shape,
                expected_dtype,
                no_cast_reason=f"{val.data.encoding} does not cast on device",
            )

            # Returns a framework-agnostic on-GPU wrapper — skip numpy coercion
            transport = get_transport(val.data.encoding)
            return transport.receive(val.model_dump())

        # keep checking for "raw" for backwards compat
        elif val.data.encoding in {"json", "raw"}:
            data = np.asarray(val.data.buffer).reshape(val.shape)
            data = _astype_checked(data, val.dtype)

        else:
            # Unreachable
            raise AssertionError(f"Unsupported encoding: {val.data.encoding}")

    except PydanticCustomError:
        # Re-raise PydanticCustomError directly without wrapping
        raise
    except Exception as e:
        raise PydanticCustomError(
            "array_decode_error",
            "Failed to decode array buffer ({encoding} encoding): {error}",
            {"encoding": val.data.encoding, "error": str(e)},
        ) from e

    data = _coerce_shape_dtype(data, expected_shape, expected_dtype, context)
    return data


def encode_array(
    arr: ArrayLike | GPUArray,
    info: Any,
    expected_shape: ShapeType,
    expected_dtype: str | None,
) -> ArrayDict | ArrayLike | GPUArray:
    """Encode a NumPy or GPU array for serialization.

    An output encoding is two orthogonal choices carried in the context (see
    :func:`tesseract_core.runtime.file_interactions.output_to_bytes`):

    - ``array_encoding`` -- how a host (CPU) array is serialized (``json`` /
      ``base64`` / ``binref``);
    - ``device_transport`` -- how a device (GPU) array is exported without a
      host copy (a transport name such as ``cuda_ipc``, or ``None`` for none).

    Each array is routed per-leaf by *where it lives*, not by a single
    whole-response choice: a GPU array is exported over the device transport when
    one is set, and every host array (plus any GPU array when no transport is
    set) is serialized via the host encoding. This is what lets one response mix
    on-device and on-host arrays. In Python mode there is nothing to serialize,
    so arrays pass through as-is.

    A :class:`~tesseract_core.runtime.experimental.BinrefArray` passes through
    Python mode as-is, is forwarded verbatim for binref output, and is loaded and
    re-encoded for any other host encoding.
    """
    from tesseract_core.runtime.config import get_config
    from tesseract_core.runtime.cuda import arrays as cuda_arrays
    from tesseract_core.runtime.experimental.binref_passthrough import (
        BinrefArray,
        load_for_inline_encoding,
    )

    context = info.context if info.context else {}
    array_encoding = context.get("array_encoding", "json")
    device_transport = context.get("device_transport")

    if isinstance(arr, BinrefArray):
        if not info.mode_is_json():
            return arr
        if array_encoding == "binref":
            return arr.to_arraydict()
        arr = load_for_inline_encoding(arr, array_encoding, context)

    is_gpu_array = cuda_arrays.has_cuda_array_interface(arr)

    # Python mode -> return the array as-is, without any host copy. GPU arrays
    # are preserved on-device so that the intermediate model_dump()/validate
    # round-trip in the runtime (see runtime.core.apply) is lossless.
    if not info.mode_is_json():
        if is_gpu_array:
            return arr
        return python_to_array(arr, expected_shape, expected_dtype, context)

    # A GPU array with a device transport set is exported by reference, staying
    # on-device. A GPU array without a transport, or any host array, falls
    # through to the host encoding below -- so a mixed payload (some GPU, some
    # CPU arrays) serializes each leaf by where it lives instead of failing.
    if device_transport is not None and is_gpu_array:
        transport = get_transport(device_transport)
        return transport.descriptor(
            transport.register(arr, context.get("device_exports"))
        )

    # Host encoding: the data must reach the host. A GPU array survived
    # validation untouched (see validate_python_or_gpu_array), so materialise it
    # here with an explicit device-to-host copy before the numpy-based coercion.
    if is_gpu_array and not isinstance(arr, np.ndarray):
        arr = cuda_arrays.cuda_array_to_host(arr)

    # Convert to a NumPy array if necessary
    arr = python_to_array(arr, expected_shape, expected_dtype, context)
    if array_encoding == "base64":
        return _dump_base64_arraydict(arr, compression=context.get("compression"))
    elif array_encoding == "binref":
        base_dir = context.get("base_dir", get_config().output_path)
        subdir = context.get("binref_dir", None)
        data, new_binref_uuid = dump_binref_arraydict(
            arr,
            base_dir=base_dir,
            subdir=subdir,
            current_binref_uuid=context.get("__binref_uuid", str(uuid4())),
            max_file_size=context.get("max_file_size", MAX_BINREF_BUFFER_SIZE),
            compression=context.get("compression"),
        )
        context["__binref_uuid"] = new_binref_uuid
        return data
    elif array_encoding == "json":
        return _dump_json_arraydict(arr)
    else:
        # Unreachable
        raise AssertionError(f"Unsupported encoding: {array_encoding}")
