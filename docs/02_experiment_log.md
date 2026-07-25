# 02 Experiment Log

Date: 2026-07-23. All commands were run from `D:\Desktop\资料准备\04_院校信息类\UMAP-HC-reproduction`.

## Verification

```powershell
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m compileall -q src tests
$env:NUMBA_CACHE_DIR="D:\Desktop\资料准备\04_院校信息类\UMAP-HC-reproduction\artifacts\cache\numba"
.\.venv\Scripts\python.exe -m pytest
```

Results:

- `pip check`: no broken requirements found.
- `compileall`: passed.
- `pytest`: 13 passed. Warnings are upstream deprecation warnings from Matplotlib/PyParsing and scikit-learn.

## Smoke tests

```powershell
.\.venv\Scripts\umaphc.exe --config configs\fpga_no_delay_rsa.yaml inspect
.\.venv\Scripts\umaphc.exe --config configs\fpga_no_delay_rsa.yaml plot --start 0 --stop 50000
.\.venv\Scripts\umaphc.exe --config configs\fpga_no_delay_rsa.yaml segment
```

Outputs:

- `artifacts/audit/h5_inventory_cli.json`
- `figures/configured_trace.png`
- `results/runs/20260723-190625-184697_equidistant_umap_hierarchical_s0`

## Failed diagnostic run

Command:

```powershell
.\.venv\Scripts\umaphc.exe --config configs\fpga_no_delay_rsa.yaml run --seed 0 --segmentation paper_sliding --embedding pca --clustering hierarchical
```

Initial failure: `ValueError: attempt to get argmax of an empty sequence`.

Cause: a rough peak could lie outside the computable left/right fine-search window. Fix: clamp the fine-search side to the nearest computable candidate. Test added: `test_fine_boundary_refinement_handles_clamped_peak_window`.

Second failed diagnostic:

- Run: `results/runs/20260723-191239-863702_paper_sliding_umap_hierarchical_s0`
- Cause: `alignment.target=max` produced a feature matrix `(1534, 817827)` because the final segment was abnormally long.
- Length stats: min 590, median 1593, p99 2551, max 817827, only one segment over 10000.
- Historical fix at that time: add `max_target_length` guard and configure
  `alignment.target=2122`. This is superseded by the current locked protocol:
  main prediction uses `alignment.target=max` with paper-style append-next
  length unification and does not use the divisibility-derived 2122 as a fixed
  operation length.

## Main run-all

Command:

```powershell
$env:NUMBA_CACHE_DIR="D:\Desktop\资料准备\04_院校信息类\UMAP-HC-reproduction\artifacts\cache\numba"
.\.venv\Scripts\umaphc.exe --config configs\fpga_no_delay_rsa.yaml run-all --evaluate
```

Run list: `logs/run-all-20260723-191824.out.log`.

Summary files:

- `results/run_all_20260723_191824_summary.csv`
- `results/run_all_20260723_191824_summary.json`

## Superseded 1534-operation full pipeline rerun with RSA recovery

This section is retained as historical evidence only. It used a fixed
`1534 x 2122` interpretation and implicit truncation assumptions before the
label-isolated locked rerun protocol existed. Do not cite the following numbers
as the main result. The current protocol treats 1534 as the `for_paper`
post-hoc reference count only when supported by SPA-GPT README plus bug-fix
commit provenance; the earlier run is superseded because of label leakage and
post-hoc choices, not because the count 1534 is inherently invalid.

Command:

```powershell
$env:NUMBA_CACHE_DIR="D:\Desktop\资料准备\04_院校信息类\UMAP-HC-reproduction\artifacts\cache\numba"
.\.venv\Scripts\umaphc.exe --config configs\fpga_no_delay_rsa.yaml run-all --evaluate --baselines --diagnostics
```

Outputs:

- stdout/stderr capture: `logs/full-run-20260723-201529.out.log`, `logs/full-run-20260723-201529.err.log`
- automatic run list: `logs/run-all-20260723-204038.out.log`
- automatic summary: `results/run_all_20260723-204038_summary.csv`
- oracle diagnostics: `results/diagnostic/20260723-204037/oracle_diagnostics.csv`

This run produced 13 full run directories: 5 UMAP-HC seeds and 8 baseline/ablation combinations. Every run continued through cluster labels, S/M mapping, strict RSA decode, robust RSA decode, recovered key-bit/hex output, and post-hoc evaluation.

Representative main seed 0:

- run: `results/runs/20260723-201532-131296_paper_sliding_umap_hierarchical_s0`
- segment count: 1534
- UMAP input: `(1534, 2122)`
- UMAP output: `(1534, 2)`
- HC clusters: 2
- robust recovered key length: 1024 bits
- robust recovered key accuracy after post-hoc comparison: 0.51953125
- complete key exact: false

Main five-seed UMAP-HC summary:

- operation accuracy mean/std: 0.6739 / 0.1046
- operation accuracy best/worst: 0.8057 / 0.5385
- NMI mean/std: 0.1271 / 0.0923
- key-bit prefix accuracy mean/std: 0.4969 / 0.0108
- complete key exact: false for every run

## Required baselines

Included in `run-all`:

- equidistant + PCA + K-Means
- paper sliding + PCA + HC
- paper sliding + UMAP + K-Means
- paper sliding + UMAP + HC

## Additional baselines

Run list: `logs/extra-baselines-20260723.out.log`.

Summary files:

- `results/extra_baselines_20260723_summary.csv`
- `results/extra_baselines_20260723_summary.json`

Additional commands:

```powershell
.\.venv\Scripts\umaphc.exe --config configs\fpga_no_delay_rsa.yaml run --seed 0 --segmentation findpeaks --embedding pca --clustering hierarchical
.\.venv\Scripts\umaphc.exe --config configs\fpga_no_delay_rsa.yaml run --seed 0 --segmentation paper_sliding --embedding tsne --clustering hierarchical
.\.venv\Scripts\umaphc.exe --config configs\fpga_no_delay_rsa.yaml run --seed 0 --segmentation paper_sliding --embedding umap --clustering kmedoids
```

Key post-hoc results:

- FindPeaks + PCA + HC: operation accuracy 0.6649, NMI 0.0024, no complete key recovery.
- Paper sliding + t-SNE + HC: operation accuracy 0.3683, NMI 0.0791, no complete key recovery.
- Paper sliding + UMAP + K-Medoids: operation accuracy 0.8207, NMI 0.2782, no complete key recovery.

## Linkage and segment-representation ablations

Additional run list:

- `logs/extra-ablation-20260723.out.log`

Summary:

- `results/extra_ablation_20260723_summary.csv`

Findings:

- HC single linkage: operation accuracy 0.6115, complete key false.
- HC complete linkage: operation accuracy 0.3227, complete key false.
- HC ward linkage: operation accuracy 0.8207, complete key false.
- zero padding: operation accuracy 0.2901, complete key false.
- center crop to 590 samples: operation accuracy 0.6473, complete key false.
- resampling to 2122 samples: operation accuracy 0.3116, complete key false.
- plain crop to 2122 samples failed as expected because some segments are shorter than 2122; the failed run is retained in `results/runs`.

## Three diagnostic rounds

1. Hypothesis: the implementation failed because fine-search windows did not handle edge peaks. Supported. Fixing clamped candidates allowed paper sliding to run.
2. Hypothesis: using the paper's "extend to maximum length" literally is unsafe on this H5 because one abnormal final segment dominates max length. Supported. Fixed target 2122 and a safety limit made UMAP runs feasible.
3. Hypothesis: poor final key recovery is caused by clustering choice alone. Not supported. K-Medoids improved operation accuracy but still produced invalid RSA operation grammar and failed key recovery.
