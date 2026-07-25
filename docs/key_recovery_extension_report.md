# Key recovery extension report

This report is for the independent RSA key-recovery extension after the frozen S2 run:

`results/followup_paper_experiments/runs/20260725-024725-402468_peakdistance_umap_hierarchical_s0`

It does not modify or rerun locked S0/S2, S2 Peakdistance segmentation, UMAP, HC, or any frozen S2 prediction artifact.

## Scope separation

| Layer | Status | Notes |
|---|---:|---|
| Paper-faithful strict recovery | failed in prior locked evaluation | Minority-cluster S/M mapping plus strict `S->0`, `SM->1`. |
| Existing hard-label robust recovery | failed as generic exact recovery | Frozen S2 hard-label soft-DP top1 bit accuracy is `0.728515625`; exact is `false`. |
| New soft-score Top-K recovery | failed | Top-1000 does not contain the true key. |
| Dataset-specific periodicity control | exact control only | Reconstructs `0xf0...f0`, but uses dataset-specific periodic structure and is excluded from generic search/selection. |

## Public RSA metadata audit

Output: `results/key_recovery_extension/rsa_metadata_audit.json`

- Public fields available: `N`, `E`, `ciphertext`.
- Reference/private field available for metadata audit only: `D`.
- `N`: shape `[128]`, dtype `int32`.
- `E`: scalar, dtype `int32`, value `65537`.
- `ciphertext`: shape `[128]`, dtype `int32`.
- plaintext/message/output: not present in this H5.
- Audited integer interpretations: big-endian and little-endian listed-byte conversion.
- `ciphertext < N`: true for both tested interpretations.
- Reference `D` public RSA formula check:
  - big-endian: false
  - little-endian: false
- `public_verification_available = false`.

Because the reference `D` itself does not satisfy `pow(pow(ciphertext, D, N), E, N) == ciphertext` under the audited interpretations, public fields cannot reliably filter candidates. This does not prove any candidate is wrong; it means public verification lacks discriminating authority for this dataset interpretation.

## Operation sequence alignment audit

Outputs:

- `results/key_recovery_extension/20260725-024725-402468_peakdistance_umap_hierarchical_s0/alignment_error_profile.csv`
- `results/key_recovery_extension/20260725-024725-402468_peakdistance_umap_hierarchical_s0/alignment_summary.json`

Summary:

- predicted operation count: `1537`
- reference operation count: `1534`
- insertions: `3`
- deletions: `0`
- substitutions: `33`
- matches: `1501`
- normalized edit similarity: `0.9765777488614183`
- first failure index: `70`
- longest exact prefix: `70`
- longest exact suffix: `4`

## Soft operation scores

Outputs:

- `operation_soft_scores.npy`, shape `[1537, 2]`
- `operation_confidence.csv`
- `soft_score_metadata.json`

Method:

- Uses frozen S2 `embedding.npy` and `cluster_labels.npy`.
- Minority cluster maps to Multiply; majority cluster maps to Square.
- Distance is the mean of Euclidean distance to class centroid and class medoid.
- `P(S)` and `P(M)` are obtained by softmax over negative distances.
- Temperature is the median nonzero absolute distance difference: `13.483863207540004`.
- `private_key_values_read = false`.
- `contains_f0_or_periodicity_prior = false`.

## Soft-score Top-K recovery protocol

Output: `recovery_config.json`

- algorithm: soft-score grammar Top-K decoder
- top_k: `1000`
- expected full bits: `1024`
- observed trace bits: `1023`
- prepend removed prefix: `"1"`
- max observed per bit: `4`
- extra operation penalty: `1.25`
- extra low-confidence bonus: `0.50`
- missing operation penalty: `1.75`
- ranking: total cost, then lexicographic bits; no `D`
- contains periodicity prior: `false`

Candidate generation output:

- `topk_candidates.csv`
- `topk_candidates.jsonl`
- `top1_alignment.csv`
- `recovery_summary.json`
- `candidate_manifest.json`

Candidate manifest SHA256:

`df731d09e394b90b93cc66899a98b8f76f78729e5482861b6191d3a5420252c5`

Top1 edit/cost summary:

- total cost: `527.7362836539554`
- insertion count: `15`
- deletion count: `0`
- substitution count: `0`

## Top-K post-hoc evaluation

Output: `topk_evaluation_summary.json`

This stage is the only extension stage that reads `/metadata/D`.

- top1 bit accuracy: `0.634765625`
- top1 complete-key exact: `false`
- best Top-K bit accuracy: `0.6845703125`
- true key rank: `null`
- top10 hit: `false`
- top100 hit: `false`
- top1000 hit: `false`
- true key candidate cost: `null`
- true key in candidate set: `false`

## Tests and leakage guards

- Extension unit tests: `9` passed, `0` failed.
- Full pytest suite: `66` passed, `0` failed.
- Candidate generation now explicitly rejects private-key hint keys such as `D`, `private_key`, `reference_bits`, and `truth_bits`.
- The standalone evaluator is still the only extension stage allowed to read `/metadata/D`.

## Three-result comparison

| Result | Bit accuracy | Complete-key exact | Notes |
|---|---:|---:|---|
| Generic hard-label top1 | `0.728515625` | false | Existing frozen S2 hard-label/soft-DP result. |
| New soft-score Top-K top1 | `0.634765625` | false | Uses centroid/medoid probability scores; true key not in Top-1000. |
| Dataset-specific periodicity control | `1.0` | true | Exact control only; excluded from generic candidates and selection. |

## Final verdict

The generic soft-score Top-K extension did not achieve complete private-key recovery from the frozen S2 output. It also did not improve top1 bit accuracy over the existing hard-label result.

The dataset-specific periodicity control reconstructs the reference key, but it is not a generic recovery result and must not be used to claim generic UMAP-HC/S2 key recovery success.

Failure bottleneck: the true key was not generated within the fixed Top-1000 generic soft-score candidate budget, and public RSA verification is unavailable because the audited public fields do not validate the reference `D`.
