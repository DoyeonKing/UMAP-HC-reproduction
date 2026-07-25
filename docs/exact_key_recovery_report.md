# Exact soft-DP key recovery report

Run:

`20260725-024725-402468_peakdistance_umap_hierarchical_s0`

Scope:

- Does not modify, rerun, or overwrite locked S0/S2.
- Does not modify UMAP, segmentation, clustering, embeddings, labels, or predicted operations.
- Exact Top-1 and exact Top-100 candidate generation do not read `/metadata/D`.
- `/metadata/D` is read only in post-hoc evaluation.

## Cost consistency audit

Output: `results/exact_key_recovery/20260725-024725-402468_peakdistance_umap_hierarchical_s0/cost_consistency_audit.json`

- all_compared_costs_same_scope: `true`
- same_operation_soft_scores: `true`
- same_insertion_deletion_substitution_weights: `true`
- same_prefix_constraint: `true`
- same_expected_full_bits: `true`
- same_observed_trace_bits: `true`
- same_tail_consumption_rule: `true`
- same_observation_consumption_rule: `true`
- beam_returned_cost: `527.7362836539554`
- reachable_true_key_cost: `509.8644577016008`
- beam_returned_cost_gt_reachable_true_key_cost: `true`

Interpretation: the earlier statement that the beam returned a higher-cost candidate than a reachable true-key path is valid under the audited shared cost scope.

## Exact Top-1 DP

Output directory:

`results/exact_key_recovery/20260725-024725-402468_peakdistance_umap_hierarchical_s0`

Candidate-generation outputs:

- `exact_top1_candidate.json`
- `exact_top1_alignment.csv`
- `exact_dp_summary.json`
- `exact_dp_config.json`

DP statistics:

- total_state_count: `1278847`
- max_layer_state_count: `1538`
- total_transition_count: `12760318`
- runtime_seconds: `215.3048337000073`
- exact_top1_cost: `504.99008545602044`
- insertion_count: `0`
- deletion_count: `0`
- substitution_count: `30`

Post-hoc evaluation:

- exact_dp_top1_bit_accuracy: `0.7119140625`
- exact_dp_complete_key_exact: `false`
- exact_dp_top1_cost: `504.99008545602044`
- true_key_path_cost: `509.8644577016008`
- cost_difference: `-4.874372245580389`
- true_key_equals_exact_global_top1: `false`
- first_wrong_bit: `32`

Interpretation: removing beam pruning improves over the beam soft Top-1, but the exact global Top-1 under the current soft score model is still not the true key. The true key is reachable but not globally minimum-cost.

## Exact Top-100

Implemented only because exact Top-1 was not the true key.

Algorithm:

`A* k-shortest path over the exact DP DAG using exact reverse-DP costs; not global beam search.`

Outputs:

- `exact_top10_candidates.csv`
- `exact_top10_candidates.jsonl`
- `exact_top100_candidates.csv`
- `exact_top100_candidates.jsonl`
- `exact_top100_posthoc_evaluation.csv`
- `exact_topk_summary.json`
- `exact_topk_posthoc_evaluation.json`

Top-K statistics:

- top_k_requested: `100`
- candidate_count: `100`
- reverse_dp_seconds: `229.23624119999295`
- runtime_seconds: `236.2914291999914`
- heap_popped: `38609`
- heap_pushed: `383891`

Post-hoc Top-K evaluation:

- top10_hit: `false`
- top100_hit: `false`
- true_key_rank: `null`
- true_key_candidate_cost: `null`
- best_top100_bit_accuracy: `0.8681640625`

## Comparison with retained formal results

| Method | Top-1 bit accuracy | Complete key exact | Notes |
|---|---:|---:|---|
| hard-label Top-1 | `0.728515625` | false | Prior frozen result |
| beam soft Top-1 | `0.634765625` | false | Prior frozen generic soft result |
| exact soft DP Top-1 | `0.7119140625` | false | New no-beam exact Top-1 |
| exact soft DP Top-100 | best `0.8681640625` | false | true key not in Top-100 |

Final verdict:

The cost scope is consistent. Beam pruning did hide lower-cost paths, but exact no-beam Top-1 still does not recover the true key because the true key is not the global minimum under the current soft-score cost model. Exact Top-100 also does not contain the true key.
