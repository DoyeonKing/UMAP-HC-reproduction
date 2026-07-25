# 10 Failure Localization

This document localizes why the current FPGA H5 run does not recover the private key, without using the true key to tune the final unsupervised attack output.

Main evidence:

- Full command: `umaphc --config configs\fpga_no_delay_rsa.yaml run-all --evaluate --baselines --diagnostics`
- Summary: `results/run_all_20260723-204038_summary.csv`
- Oracle diagnostics: `results/diagnostic/20260723-204037/oracle_diagnostics.csv`

| Hypothesis | Verification | Result | Conclusion |
|---|---|---|---|
| Wrong H5 dataset | `inspect` and config use `/traces/FPGA_RSA_noDelay_for_paper`; original is separately inventoried | H5 loads and shape is `(3259392, 1)` | Not a runtime read error |
| `for_paper` vs `original` selection error | Both datasets are inventoried; main config intentionally uses `for_paper` | `for_paper` is the provided paper-oriented trace, but relationship to original is undocumented | Cannot exclude preprocessing mismatch |
| Wrong operation count | Superseded: derived true labels after dropping two operations have 1534 operations | superseded segmentation outputs 1534 segments | Replaced by verified 1536-operation default |
| Rough segmentation unreasonable | saved rough peaks and overlay | 1533 rough positions selected from 1918 candidates in default sliding config | Count is plausible; locations still need caution |
| Fine segmentation not paper-faithful | formula mapping in `docs/09`; local windows saved | Eq. (11)-(15)-style windows are implemented | Implementation exists; exact paper constants missing |
| Tail boundary failure | oracle diagnostics length stats | max length 817827 while p99 is 2551 | Strong evidence of one tail segmentation abnormality |
| Segment alignment destroys leakage | alignment target fixed at 2122 and segment overlays saved | avoids tail explosion but is an engineering assumption | Possible contributor |
| Segment representation alone is the problem | `results/extra_ablation_20260723_summary.csv` compares zero pad, center crop, resample, paper append-next | all tested representations still fail complete key recovery | representation contributes but is not the only failure point |
| UMAP parameters unreasonable | five seeds run; UMAP metadata saved | accuracy varies from 0.5385 to 0.8057 | UMAP seed/embedding instability contributes |
| HC linkage/distance unsuitable | baseline table includes KMeans, KMedoids, HC | KMedoids reaches 0.8207 operation accuracy but key still fails | clustering contributes, but is not sole issue |
| HC linkage variant is the only problem | `results/extra_ablation_20260723_summary.csv` compares single/complete/average/ward | ward reaches 0.8207 operation accuracy but complete key remains false | Linkage affects operation labels but does not solve RSA recovery |
| S/M mapping wrong | minority, grammar, and oracle mappings are separated | grammar and oracle outputs are saved; oracle still fails complete key | mapping not sufficient to recover key |
| RSA grammar model wrong | strict and robust decoders both output bits/hex and diagnostics | strict output length often less than 1024; robust outputs 1024 with edits | grammar mismatch/noisy sequence is a major contributor |
| D byte/bit order wrong | post-hoc uses `np.unpackbits(..., bitorder="big")`; D is all `0xF0` | all-F0 is invariant by byte order at byte level but not by bit order | bit order unlikely to explain all failures |
| RSA implementation differs from simple square-and-multiply | recovered sequences violate strict grammar | robust decoder needs many edits | plausible contributor |
| Metric alignment error | operation accuracy, strict key, robust key, oracle key eval are separated | robust key length 1024 but complete key false | metric path now explicit |

## Diagnostic upper bound

The oracle diagnostic uses true operation labels only under `results/diagnostic`. It does not alter clusters or recovered keys.

For main UMAP-HC seeds, oracle logistic-regression accuracy on the saved embedding is about 0.82-0.85. This suggests the embedding contains some operation information, but unsupervised clustering/mapping/RSA decoding still loses enough structure to fail full key recovery.

## Current strongest evidence

The failure is not one isolated coding omission anymore. The full chain executes to recovered key bits and hex. The remaining failure is localized to a combination of:

1. abnormal segmentation tail and uncertain boundaries;
2. feature alignment assumptions;
3. UMAP/clustering instability;
4. noisy S/M sequence that requires many robust-decoder edits;
5. possible mismatch between the H5 RSA implementation and the simple left-to-right square-and-multiply model.

This historical note is superseded by the current provenance policy:
`original` uses a post-hoc reference count of 1536 operations, while
`for_paper` uses a post-hoc reference count of 1534 operations after removing
the first two operations. Neither count is passed into prediction-stage
segmentation, UMAP, HC, S/M mapping, or parameter selection.
