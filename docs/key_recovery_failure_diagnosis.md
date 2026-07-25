# Frozen S2 key-recovery failure diagnosis

This report is a post-hoc diagnosis for the frozen S2 run:

`results/followup_paper_experiments/runs/20260725-024725-402468_peakdistance_umap_hierarchical_s0`

It does not modify, rerun, overwrite, optimize, regenerate, or rerank locked S0/S2 results or generic Top-K candidates. `/metadata/D` is read only inside diagnostic post-hoc evaluation.

## Formal frozen results retained

These are still the formal results:

- hard-label top1 bit accuracy: `0.728515625`
- soft-score top1 bit accuracy: `0.634765625`
- top1000 hit: `false`
- public verification available: `false`
- complete-key exact: `false`

## Output directory

`results/key_recovery_failure_diagnosis/20260725-024725-402468_peakdistance_umap_hierarchical_s0`

Generated files:

- `diagnosis_summary.json`
- `true_key_constrained_path_summary.json`
- `true_key_alignment.csv`
- `oracle_ablation_summary.json`
- `oracle_ablation_results.csv`
- `soft_score_calibration_summary.json`
- `soft_score_calibration.csv`
- `soft_score_calibration_bins.csv`
- `substitution_soft_scores.csv`
- `beam_pruning_summary.json`
- `true_prefix_survival.csv`

## 1. True-key constrained path audit

The true 1024-bit key was fixed post-hoc and aligned under the existing soft DP transition model without changing parameters or candidate ranking.

- true_key_path_reachable: `true`
- true_key_path_total_cost: `509.8644577016008`
- best_candidate_cost: `527.7362836539554`
- cost_gap_to_best: `-17.871825952354584`
- insertion_count: `3`
- deletion_count: `0`
- substitution_count: `33`
- first_unreachable_bit: `null`

Interpretation: the true-key path is reachable and is not intrinsically too expensive under the full soft DP model. Its full-path cost is lower than the generic Top-1 candidate cost, so the loss is not explained by final scoring alone.

## 2. Post-hoc oracle ablations

These are diagnostic-only oracle edits and are not generic recovery results.

| Ablation | decoded bit count | bit accuracy | complete_key_exact | first_wrong_bit |
|---|---:|---:|---:|---:|
| A. reference operations -> strict decoder | 1024 | 1.0 | true | null |
| B. remove only 3 predicted insertions | 993 | 0.5307150050352467 | false | 47 |
| C. fix only 33 substitutions | 1025 | 0.99609375 | false | 1014 |
| D. remove insertions and fix substitutions | 1024 | 1.0 | true | null |

Interpretation: the 33 substitutions dominate bit-accuracy failure. The 3 insertions still prevent exact recovery, but after substitutions are fixed they mainly cause a late length/exactness problem.

## 3. Soft-score calibration audit

True operation labels are used only post-hoc.

- labeled_operation_count: `1534`
- correct_operation_count: `1501`
- wrong_operation_count: `33`
- mean_confidence_correct_operations: `0.7296073540959197`
- mean_confidence_wrong_operations: `0.6080534595107179`
- wrong_but_high_confidence_threshold: `0.8`
- wrong_but_high_confidence_count: `0`
- NLL: `0.3296379039128332`
- Brier score: `0.08053772693651631`
- ROC-AUC: `0.9988598822005803`
- substitution_point_count: `33`

10-bin calibration table:

| confidence bin | count | mean confidence | accuracy |
|---|---:|---:|---:|
| 0.0-0.1 | 0 | null | null |
| 0.1-0.2 | 0 | null | null |
| 0.2-0.3 | 0 | null | null |
| 0.3-0.4 | 0 | null | null |
| 0.4-0.5 | 0 | null | null |
| 0.5-0.6 | 0 | null | null |
| 0.6-0.7 | 321 | 0.6729804983526964 | 0.9003115264797508 |
| 0.7-0.8 | 1213 | 0.7412857895223528 | 0.9991755976916735 |
| 0.8-0.9 | 0 | null | null |
| 0.9-1.0 | 0 | null | null |

Interpretation: the soft scores are not overconfident on the wrong operations by the configured high-confidence threshold. Wrong operations have lower mean confidence than correct operations, and none of the 33 wrong operations has confidence >= `0.8`.

## 4. Beam pruning audit

The true key prefix was tracked post-hoc through the existing beam/DP candidate process.

- top_k: `1000`
- first_true_prefix_pruned_bit: `384`
- rank_before_pruning: `1271`
- cost_gap_at_pruning: `1.5219445453324454`
- true_prefix_survived_all_bits: `false`

Interpretation: the true key is lost by beam pruning at bit `384`. At that step the true prefix exists before pruning, but its rank is `1271`, outside Top-1000.

## Final diagnosis

- True-key path reachable? Yes.
- Soft score overconfident? No clear evidence; wrong operations are not high-confidence under the `0.8` threshold.
- Lost because of low final score or beam pruning? Beam pruning. The full true-key constrained path has lower cost than the recorded generic Top-1, but the true prefix is pruned at bit `384`.
- Which matters more, 3 insertions or 33 substitutions? The 33 substitutions have the larger bit-accuracy impact; the 3 insertions mainly block exact recovery after substitutions are fixed.
