"""Variable-length sequence construction that preserves physical timing."""

import numpy as np


def make_sequence_prefix(values, timestamps, fs_index, valid, interpolated, requires_next_frame=False):
    values = np.asarray(values)
    times = np.asarray(timestamps, dtype=float)
    valid = np.asarray(valid, dtype=bool)
    interpolated = np.asarray(interpolated, dtype=bool)
    if values.ndim < 2:
        raise ValueError("values must have a time axis and at least one feature axis")
    length = values.shape[0]
    if times.shape != (length,):
        raise ValueError("timestamps length must match values")
    if valid.shape[0] != length or interpolated.shape[0] != length:
        raise ValueError("mask lengths must match values")
    if valid.shape != interpolated.shape:
        raise ValueError("valid and interpolated masks must have matching shapes")
    if not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("timestamps must be finite and strictly monotonic")
    if fs_index < 0 or fs_index >= length:
        raise ValueError("fs_index must refer to a frame in the source sequence")

    stop = int(fs_index) + 1 - int(bool(requires_next_frame))
    if stop <= 0:
        raise ValueError("no safe samples remain at the FS cutoff")
    prefix_times = times[:stop]
    elapsed = prefix_times - prefix_times[0]
    delta_t = np.diff(prefix_times, prepend=prefix_times[0])
    return {
        "values": values[:stop],
        "elapsed_seconds": elapsed,
        "delta_t": delta_t,
        "valid": valid[:stop],
        "interpolated": interpolated[:stop],
        "padding": np.zeros(stop, dtype=bool),
    }
