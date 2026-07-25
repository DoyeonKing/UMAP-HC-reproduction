from __future__ import annotations

import numpy as np
from scipy.ndimage import uniform_filter1d


def moving_average(trace: np.ndarray, window: int) -> np.ndarray:
    trace = np.asarray(trace, dtype=np.float64)
    if window <= 1:
        return trace.copy()
    if window > trace.size:
        raise ValueError("Smoothing window exceeds trace length")
    return uniform_filter1d(trace, size=int(window), mode="nearest")


def preprocess_trace(trace: np.ndarray, *, smoothing_window: int = 1, center: bool = False, scale: bool = False) -> np.ndarray:
    result = moving_average(trace, int(smoothing_window))
    if center:
        result = result - float(result.mean())
    if scale:
        std = float(result.std())
        if std == 0:
            raise ValueError("Cannot scale a constant trace")
        result = result / std
    if not np.isfinite(result).all():
        raise ValueError("Preprocessing produced non-finite values")
    return result

