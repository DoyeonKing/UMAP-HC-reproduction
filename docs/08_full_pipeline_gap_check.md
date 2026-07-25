# 08 Full Pipeline Gap Check

Date: 2026-07-23. Scope: current implementation under `D:\Desktop\资料准备\04_院校信息类\UMAP-HC-reproduction`.

This file audits the actual code path, not the README claim.

| Item | Source file | Function | Input | Output | Actually run? | Result file | Placeholder? | Paper-faithful? | Current issue | Fix/action |
|---|---|---|---|---|---|---|---|---|---|---|
| H5 reading | `src/umaphc/io.py` | `load_trace`, `inspect_h5` | absolute H5 path | trace array, inventory | yes | `artifacts/audit/h5_inventory_cli.json` | no | yes for input | none | keep |
| Original trace selection | `src/umaphc/io.py` + config | `load_trace` | `/traces/FPGA_RSA_noDelay_original` if configured | trace array | yes through inspect | inventory JSON | no | usable baseline | not main default | documented |
| for_paper trace selection | config | `data.trace_dataset` | `/traces/FPGA_RSA_noDelay_for_paper` | trace array | yes | run dirs | no | reasonable current target | H5 length contradiction | documented |
| Moving-average preprocessing | `src/umaphc/preprocessing.py` | `moving_average`, `preprocess_trace` | trace | processed trace | yes | `preprocessed.npy` | no | paper uses smoothing in segmentation | paper window unspecified | config assumption |
| Rough segmentation | `src/umaphc/segmentation.py` | `findpeak_segmentation` | processed trace | rough positions/boundaries | yes | `rough_positions.npy`, `boundaries.npy` | no | partial | needs candidate overlay figure | add visualization |
| Paper sliding fine segmentation | `src/umaphc/segmentation.py` | `refine_boundary`, `sliding_segmentation` | rough peaks | refined boundaries | yes | `boundaries.npy`, `segments_table.csv` | no | implements Eq. (11)-(15)-style left/right gradient midpoint | exact paper constants missing | document assumptions |
| Formula (11) | `src/umaphc/segmentation.py` | `_transition_scores` right window part | local positions | right-left mean difference | yes | code + diagnostics | no | yes as discrete gradient proxy | notation not named alpha in code | document line mapping |
| Formula (12) | `src/umaphc/segmentation.py` | `refine_boundary` | right gradients | `alpha_current` | yes | diagnostics implied | no | yes | alpha array not saved per boundary | add selected diagnostics if needed |
| Formula (13) | `src/umaphc/segmentation.py` | `_transition_scores` left window part | local positions | left transition score | yes | code + diagnostics | no | yes as discrete proxy | same as above | document |
| Formula (14) | `src/umaphc/segmentation.py` | `refine_boundary` | left gradients | `beta_previous` | yes | diagnostics implied | no | yes | beta array not saved per boundary | add selected diagnostics if needed |
| Formula (15) | `src/umaphc/segmentation.py` | `refine_boundary` | alpha/beta | midpoint boundary | yes | `boundaries.npy` | no | yes | no local formula plot yet | add visualization |
| Segment length unification | `src/umaphc/features.py` | `extract_aligned_segments` | trace, boundaries | matrix | yes | `segments.npy`, `feature_metadata.json` | no | paper append-next implemented | fixed target 2122 is engineering assumption | documented |
| UMAP | `src/umaphc/embedding.py` | `embed_segments` | segment matrix | embedding | yes | `embedding.npy`, `embedding_metadata.json` | no | yes for reported RSA dimension/neighbors | missing paper `min_dist` | config assumption |
| Hierarchical clustering | `src/umaphc/clustering.py` | `cluster_embedding` | embedding | cluster labels/linkage | yes | `cluster_labels.npy`, `linkage.npy` | no | yes | linkage variants not all run in old outputs | run diagnostics/baselines |
| Dendrogram | `src/umaphc/plotting.py` | `plot_dendrogram` | linkage | PNG | yes for HC | `dendrogram.png` | no | yes | none | keep |
| Cluster label mapping | `src/umaphc/recovery.py` | `map_clusters_by_rsa_grammar`, `map_clusters_minority`, `map_clusters_oracle` | cluster labels | S/M operations | yes | `operations_*.npy`, `operation_mapping.json` | no | yes; oracle is post-hoc only | none for implementation | keep |
| RSA operation sequence | `src/umaphc/recovery.py` | mapping functions | cluster labels | S/M arrays | yes | `operation_sequence_*.png` | no | yes | noisy sequences remain | reported |
| RSA key parsing | `src/umaphc/recovery.py` | `strict_square_multiply_decode`, `robust_square_multiply_decode` | S/M sequence | recovered bits/hex | yes | `recovered_key_*json` | no | yes, with assumptions | recovered key does not match D | reported |
| Metrics | `src/umaphc/evaluation.py`, `src/umaphc/recovery.py` | `evaluate_operations`, `compare_key_bits` | predictions and post-hoc labels | operation/key metrics | yes after evaluate | `metrics_external.json` | no | yes | old metrics were grammar-light | rerun |
| Visualization | `src/umaphc/plotting.py` | plot functions | arrays | PNG | partial | run dirs, `figures` | no | partial | missing full requested 20-figure set | add/report available figures |
| Required baselines | `src/umaphc/cli.py` | `_baseline_configs` | config | 8 run configs | yes | `results/run_all_20260723-204038_summary.csv` | no | yes as baselines | none | keep |
| Ablations | `src/umaphc/cli.py` | `baselines`, `run-all --baselines` | config | baseline outputs | yes | run dirs listed in summary CSV | no | yes | none | keep |
| Multi-seed UMAP | `src/umaphc/cli.py` | `run-all` | seeds | five main runs | yes | run dirs, summary CSV | no | yes | unstable results | reported |
| Full CLI entry | `src/umaphc/cli.py` | `run-all --evaluate --baselines --diagnostics` | config | full result set | yes | `logs/run-all-20260723-204038.out.log`, `results/diagnostic/20260723-204037` | no | yes | none for execution | keep |

Immediate gap summary:

1. The main missing function was full RSA key recovery after clustering. It is now implemented and was run on the real H5.
2. The old baseline set had four required combinations. The latest full command ran eight baseline/ablation combinations.
3. Visualization coverage now has a 20-item manifest at `figures/visualization_manifest.csv`.
4. Oracle diagnostics are separated under `results/diagnostic/20260723-204037` and are not mixed into main unsupervised metrics.
