# 09 Sliding Segmentation Implementation

This document maps the paper's public sliding segmentation description to the
current implementation.

## Code locations

| Paper concept | Implementation | Output evidence |
|---|---|---|
| Moving average before rough segmentation | `src/umaphc/segmentation.py::_peak_signal` and `src/umaphc/preprocessing.py::moving_average` | `rough_peak_overlay.png` |
| Candidate peaks `lambda_i` | `src/umaphc/segmentation.py::findpeak_segmentation` | `rough_positions.npy` |
| Eq. (11), signed right-window minus left-window mean | `src/umaphc/segmentation.py::_transition_scores_from_prefix` | `fine_window_*.png` |
| Eq. (12), current operation start `alpha_i` | `src/umaphc/segmentation.py::refine_boundary`, `alpha_current = argmax(right_gradients)` | `fine_window_diagnostics.json`, `fine_boundaries_table.csv` |
| Eq. (13), signed reverse mean difference | `src/umaphc/segmentation.py::_left_transition_scores_from_prefix` | `fine_window_*.png` |
| Eq. (14), previous operation end `beta_(i-1)` | `src/umaphc/segmentation.py::refine_boundary`, `beta_previous = argmax(left_gradients)` | `fine_window_diagnostics.json`, `fine_boundaries_table.csv` |
| Eq. (15), final adjacent boundary | `midpoint = round((beta_previous + alpha_current) / 2)` | `boundaries.npy`, `segments_table.csv` |

## Prefix-sum performance requirement

The cumulative sum is computed once for the whole trace before entering the
fine-refinement loop in `sliding_segmentation`. The same prefix sum is passed
to every `refine_boundary` call and to visual diagnostic window calculations.
It is not recomputed for every rough peak during the main fine segmentation.

This is only an equivalent performance optimization: the left/right window
means, `alpha_i`, `beta_(i-1)`, and final midpoint boundary are tested against
the direct-mean implementation.

## What is not paper sliding

The following are implemented only as baselines and are not labeled as paper
sliding:

- `equidistant`
- `findpeaks`
- `peakdistance`

The main paper-style method is `paper_sliding`. It first finds rough candidate
peaks and then refines boundaries using left/right sliding gradient windows.

## Current boundary

The segmentation flow implements the paper's fine-segmentation core, but it
does not claim to be fully equivalent to the paper's original implementation.
The paper does not fully specify rough-peak thresholds, first/last boundary
handling, midpoint rounding, or the last-segment completion policy.

The current locked baseline also does not force the operation count to 1536 or
1534 during prediction. Those counts are post-hoc references only:

- `original`: 1536 operations
- `for_paper`: 1534 operations after removing the first two operations
