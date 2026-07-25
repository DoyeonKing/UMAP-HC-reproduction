# 07 Reproduction Report

Final functional status: the complete paper-description UMAP-HC attack pipeline is implemented and runs through recovered RSA key-bit and hexadecimal output on the available H5. The recovered key is evaluated post-hoc and is not equal to the H5 private exponent.

## Actual completed functions

- Isolated project directory was created and all new work stayed under `D:\Desktop\资料准备\04_院校信息类\UMAP-HC-reproduction`.
- The original paper, H5, and reader scripts were used read-only.
- A configuration-driven Python package was implemented for UMAP-HC-style segmentation, embedding, clustering, plotting, evaluation, and logging.
- Unit tests and synthetic PCA/UMAP pipeline tests pass.
- Real H5 inspect, plotting, segmentation, full runs, required baselines, extra baselines, and post-hoc evaluation were executed.
- Failed diagnostic runs were retained.

## Latest full pipeline evidence

- Full command: `.\.venv\Scripts\umaphc.exe --config configs\fpga_no_delay_rsa.yaml run-all --evaluate --baselines --diagnostics`
- Run summary: `results/run_all_20260723-204038_summary.csv`
- Oracle diagnostics: `results/diagnostic/20260723-204037/oracle_diagnostics.csv`
- Visualization manifest: `figures/visualization_manifest.csv`
- Representative full attack run: `results/runs/20260723-201532-131296_paper_sliding_umap_hierarchical_s0`

The representative run outputs:

- `operations_grammar.npy`, `operations_minority.npy`, `operations_oracle_posthoc.npy`
- `recovered_key_grammar_strict.json`
- `recovered_key_grammar_robust.json`
- `metrics_external.json`
- `operation_sequence_grammar.png`
- `recovered_key_robust_bit_correctness.png`

## Key comparison

Paper RSA result:

- smart-card RSA, 1561 operations
- UMAP 2D, 200 neighbors
- reported accuracy about 99.8%
- reported NMI 0.9805

Current FPGA H5 result boundary:

- FPGA no-delay RSA H5
- historical 1534/2122 and 1536/2122 fixed-block results are superseded
- current locked protocol uses `paper_sliding + UMAP + HC` without forcing
  1536 or 1534 during prediction
- `original` has post-hoc reference count 1536
- `for_paper` has post-hoc reference count 1534 with two leading operations
  removed
- position-wise operation accuracy, NMI, bit accuracy, and exact recovery stay
  `null` unless provenance confirms trace/version alignment plus byte order, bit
  order, and exponent scan direction

## Three most important limitations

1. The current H5 is not the same RSA dataset used for the paper's RSA result.
2. The H5 lacks segmentation boundaries and per-operation labels; `/metadata/D` can only support post-hoc derived labels.
3. The paper omits key implementation parameters and official code, including seeds and several segmentation details.

## Shortest rerun command

```powershell
Set-Location -LiteralPath "D:\Desktop\资料准备\04_院校信息类\UMAP-HC-reproduction"
$env:NUMBA_CACHE_DIR="D:\Desktop\资料准备\04_院校信息类\UMAP-HC-reproduction\artifacts\cache\numba"
.\.venv\Scripts\umaphc.exe --config configs\fpga_no_delay_rsa.yaml run-all --evaluate --baselines --diagnostics
```

## Tests

- `pip check`: passed.
- `compileall`: passed.
- `pytest`: 13 passed.

## Files to give another explanation assistant

- `README.md`
- `PROJECT_BOUNDARY.md`
- `configs/fpga_no_delay_rsa.yaml`
- `docs/00_reproducibility_audit.md`
- `docs/01_method_mapping.md`
- `docs/02_experiment_log.md`
- `docs/03_results_comparison.md`
- `docs/04_limitations.md`
- `docs/05_code_walkthrough.md`
- `docs/06_windows_anaconda_operation_guide.md`
- `docs/07_reproduction_report.md`
- `results/run_all_20260723_191824_summary.csv`
- `results/extra_baselines_20260723_summary.csv`
- `results/manifest.csv`
- `src/umaphc`
- `tests/test_core.py`

## Ten questions the owner should be able to explain

1. Why this is a paper-description reimplementation rather than official-source reproduction.
2. Why the paper RSA result is not directly comparable with this FPGA H5.
3. Why `/metadata/D` is not used before the explicit evaluation stage.
4. How RSA square/multiply labels are derived from a private exponent.
5. Why historical 1534/2122 and 1536/2122 fixed-block runs are superseded.
6. What paper sliding segmentation does and which parameters are missing from the paper.
7. Why `alignment.target=max` plus append-next length unification is used in the locked baseline.
8. Why UMAP needs multiple seeds.
9. Why high operation accuracy can still fail key recovery.
10. Why internal clustering metrics are not paper operation accuracy.
