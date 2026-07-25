# Latest label-isolated locked rerun report

Formal rerun timestamp: 2026-07-25 02:05-02:07 Asia/Shanghai.

Command:

```powershell
.\.venv\Scripts\python.exe -m umaphc.cli --config configs\fpga_no_delay_rsa.yaml paper-exact --seed 0
```

Summary CSV:

```text
results/run_all_20260725-020711_summary.csv
```

Run directories:

- `results/runs/20260725-020507-440944_paper_sliding_umap_hierarchical_s0`
- `results/runs/20260725-020610-843291_paper_sliding_umap_hierarchical_s0`

The earlier 1537/1538 segment outputs generated before this report are treated
as executability trials. This file records the first rerun after the current
method-boundary, provenance, and prediction/evaluation-isolation fixes were
locked.

## Locked protocol checks

- Fixed-block `1536 × 2122` reshape is disabled.
- Prediction-stage H5 audit uses `include_values=false`; it does not read
  `/metadata/D` values.
- Segmentation diagnostics record
  `reference_operation_count_read_during_prediction=false` and
  `detected_minus_reference=null`.
- Prediction artifacts are hashed in `prediction_manifest.json`.
- Post-hoc evaluation verifies the prediction manifest before reading D.
- Formal position-wise operation accuracy, NMI, bit accuracy, and exact recovery
  remain `null` because byte order, bit order, exponent scan direction, and
  trace-index alignment are not fully provenance-confirmed.

## Results

| Source | Trace dataset | Detected operations | Post-hoc reference operations | Count delta | Feature matrix | UMAP output | HC config | Cluster sizes | Formal operation accuracy | Formal NMI | Strict bit accuracy | Complete key exact | Robust edit distance |
|---|---|---:|---:|---:|---|---|---|---|---|---|---|---|---:|
| for_paper | `/traces/FPGA_RSA_noDelay_for_paper` | 1537 | 1534 | +3 | `(1537, 2430)` | `(1537, 2)` | average linkage, Euclidean, 2 clusters | `[1307, 230]` | `null` | `null` | `null` | `null` | 283 |
| original | `/traces/FPGA_RSA_noDelay_original` | 1538 | 1536 | +2 | `(1538, 2357)` | `(1538, 2)` | average linkage, Euclidean, 2 clusters | `[1345, 193]` | `null` | `null` | `null` | `null` | 364 |

Robust/Viterbi diagnostic edit counts:

- for_paper: edit distance 283; insertions 283; deletions 0; substitutions 0.
- original: edit distance 364; insertions 362; deletions 0; substitutions 2.

First failure stage for both chains: segmentation count mismatch or unresolved
trace/index semantics. UMAP and HC completed, but formal label-position metrics
are intentionally withheld.
