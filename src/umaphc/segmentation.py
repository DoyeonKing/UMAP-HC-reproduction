from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.signal import find_peaks

from .preprocessing import moving_average


@dataclass(frozen=True)
class SegmentationResult:
    boundaries: np.ndarray
    rough_positions: np.ndarray
    method: str
    diagnostics: dict[str, float | int | str]
    fine_details: list[dict[str, int | float]] = field(default_factory=list)

    @property
    def lengths(self) -> np.ndarray:
        return np.diff(self.boundaries)


def validate_boundaries(boundaries: np.ndarray, trace_length: int) -> np.ndarray:
    values = np.asarray(boundaries, dtype=np.int64)
    if values.ndim != 1 or values.size < 2:
        raise ValueError("At least two one-dimensional boundaries are required")
    if values[0] < 0 or values[-1] > trace_length:
        raise ValueError("Boundaries must stay within the trace")
    if np.any(np.diff(values) <= 0):
        raise ValueError("Boundaries must be strictly increasing")
    return values


def equidistant_segmentation(trace_length: int, count: int) -> SegmentationResult:
    if count < 2 or count > trace_length:
        raise ValueError("Invalid segment count")
    boundaries = np.rint(np.linspace(0, trace_length, count + 1)).astype(np.int64)
    boundaries = validate_boundaries(boundaries, trace_length)
    return SegmentationResult(
        boundaries=boundaries,
        rough_positions=boundaries[1:-1].copy(),
        method="equidistant",
        diagnostics={"requested_count": count, "returned_count": count},
    )


def _peak_signal(trace: np.ndarray, smoothing_window: int, polarity: str) -> np.ndarray:
    smooth = moving_average(trace, smoothing_window)
    if polarity == "positive":
        return smooth
    if polarity == "negative":
        return -smooth
    if polarity == "absolute":
        baseline = float(np.median(smooth))
        return np.abs(smooth - baseline)
    if polarity == "gradient":
        return np.abs(np.gradient(smooth))
    raise ValueError(f"Unsupported peak polarity: {polarity}")


def findpeak_segmentation(
    trace: np.ndarray,
    *,
    expected_count: int | None,
    smoothing_window: int,
    peak_distance: int,
    prominence: float | None,
    height: float | None = None,
    height_quantile: float | None = None,
    polarity: str,
    selection: str = "all_candidates",
) -> SegmentationResult:
    """Peak baseline.

    With selection='all_candidates', the detected count is an output of the
    segmentation stage. That mode is used for the original raw trace so the
    reference 1536 count is not imposed before evaluation.
    """
    signal = _peak_signal(trace, smoothing_window, polarity)
    if height is None and height_quantile is not None:
        height = float(np.quantile(signal, float(height_quantile)))
    peaks, properties = find_peaks(signal, distance=peak_distance, prominence=prominence, height=height)
    if selection == "all_candidates":
        chosen = np.sort(peaks)
    elif selection == "top_expected":
        if expected_count is None:
            raise ValueError("top_expected peak selection requires expected_count")
        required = int(expected_count) - 1
        if peaks.size < required:
            raise ValueError(f"Only {peaks.size} peaks found, need at least {required}")
        scores = properties.get("prominences", signal[peaks])
        chosen = np.sort(peaks[np.argsort(scores)[-required:]])
    else:
        raise ValueError(f"Unknown peak selection mode: {selection}")
    boundaries = validate_boundaries(np.concatenate(([0], chosen, [trace.size])), trace.size)
    return SegmentationResult(
        boundaries=boundaries,
        rough_positions=chosen,
        method="findpeaks",
        diagnostics={
            "candidate_peaks": int(peaks.size),
            "selected_peaks": int(chosen.size),
            "smoothing_window": int(smoothing_window),
            "peak_distance": int(peak_distance),
            "minimum_peak_height": None if height is None else float(height),
            "height_quantile": None if height_quantile is None else float(height_quantile),
            "minimum_peak_prominence": None if prominence is None else float(prominence),
            "polarity": polarity,
            "selection": selection,
            "returned_count": int(chosen.size + 1),
        },
    )


def peakdistance_segmentation(
    trace: np.ndarray,
    *,
    expected_count: int,
    smoothing_window: int,
    peak_distance: int,
    polarity: str,
) -> SegmentationResult:
    """Distance-driven peak segmentation baseline.

    Unlike the paper sliding method, this baseline uses only a minimum peak
    distance and signal height ordering. It is retained as a comparator.
    """
    signal = _peak_signal(trace, smoothing_window, polarity)
    peaks, _ = find_peaks(signal, distance=peak_distance)
    required = expected_count - 1
    if peaks.size < required:
        raise ValueError(f"Only {peaks.size} peaks found, need at least {required}")
    chosen = np.sort(peaks[np.argsort(signal[peaks])[-required:]])
    boundaries = validate_boundaries(np.concatenate(([0], chosen, [trace.size])), trace.size)
    return SegmentationResult(
        boundaries=boundaries,
        rough_positions=chosen,
        method="peakdistance",
        diagnostics={
            "candidate_peaks": int(peaks.size),
            "selected_peaks": int(chosen.size),
            "smoothing_window": int(smoothing_window),
            "peak_distance": int(peak_distance),
            "polarity": polarity,
            "baseline_note": "uses minimum peak distance and signal height; not paper Eq. (11)-(15)",
        },
    )


def _prefix_sum(trace: np.ndarray) -> np.ndarray:
    """One whole-trace prefix sum shared by all fine-boundary searches."""
    return np.concatenate(([0.0], np.cumsum(np.asarray(trace, dtype=np.float64), dtype=np.float64)))


def _transition_scores_from_prefix(prefix: np.ndarray, positions: np.ndarray, window: int) -> np.ndarray:
    """Difference of right/left window means, the discrete form used for Eq. (11)."""
    positions = np.asarray(positions, dtype=np.int64)
    left = (prefix[positions] - prefix[positions - window]) / window
    right = (prefix[positions + window] - prefix[positions]) / window
    return right - left


def _left_transition_scores_from_prefix(prefix: np.ndarray, positions: np.ndarray, window: int) -> np.ndarray:
    """Paper Eq. (13): left-window direction around a rough boundary."""
    positions = np.asarray(positions, dtype=np.int64)
    left_current = (prefix[positions + 1] - prefix[positions - window + 1]) / window
    right_after = (prefix[positions + window + 1] - prefix[positions + 1]) / window
    return left_current - right_after


def _transition_scores(trace: np.ndarray, positions: np.ndarray, window: int) -> np.ndarray:
    """Compatibility wrapper for Eq. (11); sliding segmentation precomputes prefix once."""
    return _transition_scores_from_prefix(_prefix_sum(trace), positions, window)


def _left_transition_scores(trace: np.ndarray, positions: np.ndarray, window: int) -> np.ndarray:
    """Compatibility wrapper for Eq. (13); sliding segmentation precomputes prefix once."""
    return _left_transition_scores_from_prefix(_prefix_sum(trace), positions, window)


def refine_boundary(
    trace: np.ndarray,
    peak: int,
    *,
    left_range: int,
    right_range: int,
    window_size: int,
    prefix: np.ndarray | None = None,
) -> tuple[int, int, int]:
    """Implement paper Eq. (11)-(15) around one rough boundary.

    Returns (midpoint, left edge of transition, right edge of transition).
    """
    n = trace.size
    beta_positions = np.arange(
        max(window_size - 1, peak - left_range),
        min(n - window_size - 1, max(peak, window_size - 1)) + 1,
        dtype=np.int64,
    )
    alpha_positions = np.arange(
        max(window_size, peak),
        min(n - window_size, peak + right_range) + 1,
        dtype=np.int64,
    )
    if beta_positions.size == 0 or alpha_positions.size == 0:
        raise ValueError("Fine-search interval is empty")
    prefix_values = _prefix_sum(trace) if prefix is None else np.asarray(prefix, dtype=np.float64)
    if prefix_values.size != n + 1:
        raise ValueError("Prefix sum length must be trace length + 1")
    right_gradients = _transition_scores_from_prefix(prefix_values, alpha_positions, window_size)
    left_gradients = _left_transition_scores_from_prefix(prefix_values, beta_positions, window_size)
    beta_previous = int(beta_positions[np.argmax(left_gradients)])
    alpha_current = int(alpha_positions[np.argmax(right_gradients)])
    midpoint = int(round((beta_previous + alpha_current) / 2.0))
    return midpoint, beta_previous, alpha_current


def sliding_segmentation(
    trace: np.ndarray,
    *,
    expected_count: int | None,
    smoothing_window: int,
    peak_distance: int,
    prominence: float | None,
    height: float | None,
    height_quantile: float | None,
    polarity: str,
    selection: str,
    left_range: int,
    right_range: int,
    window_size: int,
) -> SegmentationResult:
    rough = findpeak_segmentation(
        trace,
        expected_count=expected_count,
        smoothing_window=smoothing_window,
        peak_distance=peak_distance,
        prominence=prominence,
        height=height,
        height_quantile=height_quantile,
        polarity=polarity,
        selection=selection,
    )
    refined = []
    transition_widths = []
    fine_details: list[dict[str, int | float]] = []
    prefix = _prefix_sum(trace)
    for peak in rough.rough_positions:
        midpoint, left, right = refine_boundary(
            trace,
            int(peak),
            left_range=left_range,
            right_range=right_range,
            window_size=window_size,
            prefix=prefix,
        )
        refined.append(midpoint)
        transition_widths.append(right - left)
        fine_details.append(
            {
                "lambda_i": int(peak),
                "alpha_i": int(right),
                "beta_previous": int(left),
                "s_i": int(midpoint),
            }
        )
    if len(fine_details) < 2:
        raise ValueError("Paper sliding segmentation requires at least two rough operation points")
    typical_spacing = int(round(float(np.median(np.diff(rough.rough_positions)))))
    first_start = int(fine_details[0]["alpha_i"])
    internal_boundaries = np.asarray(refined[1:], dtype=np.int64)
    last_end = min(trace.size, int(internal_boundaries[-1]) + typical_spacing)
    # Rough peaks locate operations. Eq. (15) gives boundaries between adjacent
    # operations; trailing samples after the last typical operation are not an
    # additional cryptographic operation.
    boundaries = np.concatenate(([first_start], internal_boundaries, [last_end]))
    boundaries = validate_boundaries(boundaries, trace.size)
    diagnostics = dict(rough.diagnostics)
    diagnostics.update(
        left_range=int(left_range),
        right_range=int(right_range),
        window_size=int(window_size),
        estimated_operation_samples=typical_spacing,
        mean_transition_width=float(np.mean(transition_widths)),
            discarded_prefix_samples=int(first_start),
            discarded_tail_samples=int(trace.size - last_end),
            fine_prefix_sum_policy="computed once per full trace before Eq.(11)-(15) refinement",
            fine_prefix_sum_changes_math=False,
            eq11="signed right_mean_minus_left_mean",
            eq12="alpha_i = lambda_i + argmax(delta_r)",
            eq13="signed reverse mean difference",
            eq14="beta_(i-1) = lambda_i + argmax(delta_l) - L",
            eq15="s_i = midpoint(beta_(i-1), alpha_i)",
            first_boundary_policy="implementation choice",
            last_boundary_policy="implementation choice",
            rounding_policy="round midpoint to nearest integer",
            paper_explicit_first_last_boundaries=False,
        )
    for index, detail in enumerate(fine_details[: len(boundaries) - 1]):
        detail["segment_start"] = int(boundaries[index])
        detail["segment_end"] = int(boundaries[index + 1])
        detail["segment_length"] = int(boundaries[index + 1] - boundaries[index])
    return SegmentationResult(boundaries, rough.rough_positions, "paper_sliding", diagnostics, fine_details[: len(boundaries) - 1])


def segment_from_config(trace: np.ndarray, config: dict) -> SegmentationResult:
    method = config["method"]
    expected = config.get("expected_count")
    expected_int = None if expected is None else int(expected)
    if method == "equidistant":
        if expected_int is None:
            raise ValueError("Equidistant segmentation requires expected_count")
        return equidistant_segmentation(trace.size, expected_int)
    rough = config["rough"]
    selection = rough.get("selection", "all_candidates")
    if method == "findpeaks":
        return findpeak_segmentation(
            trace,
            expected_count=expected_int,
            smoothing_window=int(rough["smoothing_window"]),
            peak_distance=int(rough["peak_distance"]),
            prominence=rough.get("prominence"),
            height=rough.get("height"),
            height_quantile=rough.get("height_quantile"),
            polarity=rough["polarity"],
            selection=selection,
        )
    if method == "peakdistance":
        return peakdistance_segmentation(
            trace,
            expected_count=expected_int,
            smoothing_window=int(rough["smoothing_window"]),
            peak_distance=int(rough["peak_distance"]),
            polarity=rough["polarity"],
        )
    if method == "paper_sliding":
        fine = config["fine"]
        return sliding_segmentation(
            trace,
            expected_count=expected_int,
            smoothing_window=int(rough["smoothing_window"]),
            peak_distance=int(rough["peak_distance"]),
            prominence=rough.get("prominence"),
            height=rough.get("height"),
            height_quantile=rough.get("height_quantile"),
            polarity=rough["polarity"],
            selection=selection,
            left_range=int(fine["left_range"]),
            right_range=int(fine["right_range"]),
            window_size=int(fine["window_size"]),
        )
    raise ValueError(f"Unknown segmentation method: {method}")
