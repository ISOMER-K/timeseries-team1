"""FS prefix slicing primitives; all times are original seconds."""

import numpy as np


def prefix_stop(timestamps, fs_time, requires_next_frame=False):
    """Return an exclusive stop index for rows observed no later than detected FS.

    Rows whose value requires a forward difference are conservatively removed at
    the boundary, so a t+1 dependency cannot pull an FS+ frame into the input.
    """
    times = np.asarray(timestamps, dtype=float)
    if times.ndim != 1 or not len(times):
        raise ValueError("timestamps must be a non-empty one-dimensional array")
    if not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("timestamps must be finite and strictly monotonic")
    if not np.isfinite(fs_time):
        raise ValueError("FS time must be finite")
    stop = int(np.searchsorted(times, float(fs_time), side="right"))
    if requires_next_frame and stop:
        stop -= 1
    return stop
