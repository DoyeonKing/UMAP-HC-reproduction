from __future__ import annotations

import numpy as np
from scipy.signal import resample

from .segmentation import validate_boundaries


def fixed_block_segments(
    trace: np.ndarray,
    *,
    operation_count: int,
    row_length: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, float | int | str | bool]]:
    """Disabled fixed-reshape helper retained only for compatibility errors."""
    raise RuntimeError(
        "fixed_block_segments is disabled: fixed 1536x2122-style reshaping is "
        "not a valid main or control chain for this dataset."
    )


def prepared_fixed_length_segments(
    trace: np.ndarray,
    *,
    expected_count: int,
    expected_length: int | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, float | int | str | bool]]:
    raise ValueError(
        "prepared_fixed_length_segments is disabled: for_paper is a continuous trace "
        "and must be segmented with the paper sliding method, not reshaped."
    )


def standardize_segment_matrix(matrix: np.ndarray, method: str = "none") -> tuple[np.ndarray, dict[str, str]]:
    values = np.asarray(matrix, dtype=np.float64)
    if method in {"none", "", None}:
        return values.copy(), {"segment_standardization": "none"}
    if method == "global_zscore":
        std = float(values.std())
        if std == 0:
            raise ValueError("Cannot globally standardize a constant segment matrix")
        return (values - float(values.mean())) / std, {"segment_standardization": method}
    if method == "per_segment_zscore":
        raise ValueError("per_segment_zscore is disabled for the strict paper-method pipeline")
    raise ValueError(f"Unknown segment standardization method: {method}")


def extract_aligned_segments(
    trace: np.ndarray,
    boundaries: np.ndarray,
    *,
    method: str = "paper_append_next",
    target: int | str = "max",
    max_target_length: int | None = None,
) -> tuple[np.ndarray, dict[str, float | int | str]]:
    boundaries = validate_boundaries(boundaries, trace.size)
    lengths = np.diff(boundaries)
    if target == "max":
        target_length = int(lengths.max())
    elif target == "min":
        target_length = int(lengths.min())
    else:
        target_length = int(target)
    if target_length < 2:
        raise ValueError("Target segment length must be at least two")
    if max_target_length is not None and target_length > int(max_target_length):
        raise ValueError(
            f"Target segment length {target_length} exceeds configured safety limit {int(max_target_length)}"
        )
    matrix = np.empty((lengths.size, target_length), dtype=np.float64)
    for i, (start, stop) in enumerate(zip(boundaries[:-1], boundaries[1:])):
        segment = trace[start:stop]
        if method == "paper_append_next":
            extended = trace[start : min(trace.size, start + target_length)]
            if extended.size < target_length:
                raise ValueError(
                    "Paper append-next alignment cannot reach the maximum segment length "
                    "without padding/repeating; inspect the final segment boundary."
                )
            matrix[i] = extended[:target_length]
        elif method == "zero_pad":
            matrix[i] = 0.0
            matrix[i, : min(segment.size, target_length)] = segment[:target_length]
        elif method == "crop":
            if segment.size < target_length:
                raise ValueError("Crop target exceeds a segment length")
            matrix[i] = segment[:target_length]
        elif method == "center_crop":
            if segment.size < target_length:
                raise ValueError("Center-crop target exceeds a segment length")
            offset = (segment.size - target_length) // 2
            matrix[i] = segment[offset : offset + target_length]
        elif method == "resample":
            matrix[i] = resample(segment, target_length)
        else:
            raise ValueError(f"Unknown alignment method: {method}")
    if not np.isfinite(matrix).all():
        raise ValueError("Segment matrix contains non-finite values")
    metadata = {
        "n_segments": int(matrix.shape[0]),
        "n_features": int(matrix.shape[1]),
        "alignment": method,
        "length_min": int(lengths.min()),
        "length_max": int(lengths.max()),
        "length_mean": float(lengths.mean()),
        "length_std": float(lengths.std()),
    }
    return matrix, metadata
