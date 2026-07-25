# Strict paper-method UMAP-HC reproduction report

Date: 2026-07-24

Status: not yet reproduced successfully. The implementation now follows the
paper-method chain without fixed `1536 x 2122` reshape and without
per-segment z-score, but the recovered key is not equal to `/metadata/D`.

## Current code changes

| File | Purpose |
| --- | --- |
| `configs/fpga_no_delay_rsa.yaml` | Treat `for_paper` as a continuous trace; disable forced `expected_count`, fixed `2122`, and per-segment z-score; set UMAP `n_neighbors=200`, `n_components=2`, metric `euclidean`, init `spectral`. |
| `src/umaphc/segmentation.py` | Add unlabeled height-quantile peak thresholding; implement Eq. (11)-(15)-style alpha/beta/midpoint refinement; output fine boundary details; handle non-operation prefix/tail explicitly. |
| `src/umaphc/features.py` | Disable prepared fixed reshape; use paper append-next alignment with `M=max(segment_lengths)` and no padding/repeating/resampling. |
| `src/umaphc/experiment.py` | Run both traces through continuous sliding segmentation; save `fine_boundaries_table.csv`; use paper frequency mapping as the main S/M sequence; keep grammar/Viterbi only as diagnostics. |
| `src/umaphc/embedding.py` | Use UMAP `init=spectral`; record UMAP configuration, library-default note, input matrix shape, and output shape. |
| `src/umaphc/clustering.py` | Record hierarchical clustering configuration including `n_clusters`. |
| `src/umaphc/cli.py` | Add `paper-exact` one-command rerun for strict for_paper and original chains with post-hoc evaluation and summary CSV. |
| `tests/test_core.py` | Update tests so prepared reshape is rejected and clamped fine-boundary behavior is covered. |

## Verified H5 inputs

- `/traces/FPGA_RSA_noDelay_for_paper`: `(3259392, 1)`
- `/traces/FPGA_RSA_noDelay_original`: `(2613120, 1)`
- `/metadata/D`: 128 bytes of repeated `0xF0`
- `/metadata/sampleRate(Mps)`: `12`
- Post-hoc RSA reference: 1536 operations from 1024 squares and 512 multiplies.

## Paper-method correspondence

| Paper requirement | Current implementation/evidence |
| --- | --- |
| Continuous trace input | Both `/traces/FPGA_RSA_noDelay_for_paper` and `/traces/FPGA_RSA_noDelay_original` are loaded as one-dimensional traces. |
| Sliding-average rough segmentation | `rough.smoothing_window=101`; rough signal is unlabeled smoothed absolute-deviation signal. |
| Minimum peak height and distance | `height_quantile=0.85`; actual heights are saved per run; `peak_distance=1200`, chosen from the unlabeled peak-distance mode around 1592 samples. |
| No forced 1536 segmentation | `segmentation.expected_count=null`; selected peaks are all candidates passing height/distance. |
| Eq. (11)-(15) fine segmentation | `refine_boundary()` computes right and left window gradients, alpha, beta, and midpoint boundary. |
| Segment length unification | `paper_append_next`, `target=max`; no zero padding, resampling, interpolation, repeated-edge padding, or per-segment z-score. |
| UMAP | `n_neighbors=200`, `n_components=2`, metric `euclidean`, init `spectral`, random_state fixed only for repeatability. |
| Hierarchical clustering | `AgglomerativeClustering(n_clusters=2, linkage="average", metric="euclidean")`. |
| S/M mapping | Main sequence uses larger cluster as `S`, smaller cluster as `M`; best permutation is post-hoc evaluation only. |
| D access | `/metadata/D` is read only by `evaluate`, after clustering output is frozen. |

## Final rerun command

```powershell
& 'D:\Desktop\资料准备\04_院校信息类\UMAP-HC-reproduction\.venv\Scripts\python.exe' -m umaphc.cli --config configs/fpga_no_delay_rsa.yaml paper-exact --seed 0
```

This produced:

- run log: `logs/run-all-20260724-202339.out.log`
- summary CSV: `results/run_all_20260724-202339_summary.csv`
- for_paper run: `results/runs/20260724-201813-919092_paper_sliding_umap_hierarchical_s0`
- original run: `results/runs/20260724-202103-165810_paper_sliding_umap_hierarchical_s0`

## Final numeric results

| Field | for_paper continuous | original |
| --- | ---: | ---: |
| Actual detected operations | 1537 | 1538 |
| Reference operations | 1536 | 1536 |
| Segment length min / median / max | 836 / 1592 / 2430 | 826 / 1594 / 2357 |
| Unified `X.shape` | `(1537, 2430)` | `(1538, 2357)` |
| UMAP output shape | `(1537, 2)` | `(1538, 2)` |
| HC cluster sizes | `[1307, 230]` | `[1345, 193]` |
| Paper mapping operation accuracy | 0.540365 | 0.652995 |
| Best-permutation operation accuracy | 0.540365 | 0.652995 |
| NMI | 0.059532 | 0.007734 |
| Strict recovered bit length | 1024 | 1024 |
| Strict bit accuracy | 0.494141 | 0.492188 |
| Complete key exact | false | false |
| Robust edit distance | 283 | 364 |
| Robust insertions / deletions / substitutions | 283 / 0 / 0 | 362 / 0 / 2 |

The recovered hex strings are saved in each run's
`recovered_key_minority_strict.json` and
`recovered_key_minority_robust.json`. They do not match the full
`0xF0...F0` private exponent.

## Required output artifacts

Each final run directory contains:

- `segments_table.csv`
- `fine_boundaries_table.csv`
- `segmentation_diagnostics.json`
- `feature_metadata.json`
- `embedding_metadata.json`
- `clustering_metadata.json`
- `metrics_internal.json`
- `metrics_external.json`
- `recovered_key_minority_strict.json`
- `recovered_key_minority_robust.json`
- `trace_overview.png`
- `rough_peak_overlay.png`
- `segmentation.png`
- `fine_window_00_peak_*.png` through `fine_window_05_peak_*.png`
- `segment_lengths.png`
- `embedding_clusters.png`
- `dendrogram.png`

## Failure localization

The first failure stage is after UMAP-HC clustering and the paper S/M frequency
mapping: operation accuracy is far below the paper RSA level and the strict RSA
parse remains structurally invalid. The segmentation stage is no longer using
fixed reshape or forced 1536 segments, but it detects 1537/1538 operations
instead of the 1536-operation post-hoc reference. The current result must
therefore be reported as not yet successfully reproducing the paper RSA result.

## Test result

```text
22 passed
```
