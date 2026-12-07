from __future__ import annotations

import numpy as np
import soxr


def to_int16(samples: np.ndarray | bytes | bytearray | memoryview) -> np.ndarray:
    if isinstance(samples, (bytes, bytearray, memoryview)):
        return np.frombuffer(samples, dtype=np.int16).copy()

    arr = np.asarray(samples)
    if arr.dtype == np.int16:
        return arr
    if arr.dtype.kind == "f":
        arr = np.clip(arr, -1.0, 1.0) * 32767.0
    return arr.astype(np.int16)


def resample_int16(samples: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    arr = to_int16(samples)
    if sr_in == sr_out:
        return arr
    floats = arr.astype(np.float32) / 32768.0
    out = soxr.resample(floats, sr_in, sr_out, quality="HQ")
    return (np.clip(out, -1.0, 1.0) * 32767.0).astype(np.int16)
