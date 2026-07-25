# Final reproduction report

This report evaluates the frozen locked prediction artifacts. It does not rerun or overwrite the two S0 locked baselines.

## Strict key recovery verdict

- for_paper: Strict key recovery failed. predicted/reference operations = 1537/1534, count delta = 3, syntax_valid = True, complete_key_exact = False.
- original: Strict key recovery failed. predicted/reference operations = 1538/1536, count delta = 2, syntax_valid = False, complete_key_exact = False.

Strict key recovery failed.

First failure stage: segmentation cardinality / trace-index alignment mismatch. The locked paper-sliding pipeline detected 1537 operations for for_paper against the 1534 post-hoc reference and 1538 operations for original against the 1536 post-hoc reference.

## Robust/Viterbi diagnostic

- for_paper robust exact = False, bit accuracy = 0.490234, first wrong bit = 0, grammar repair edit distance = 283.
- original robust exact = False, bit accuracy = 0.492188, first wrong bit = 0, grammar repair edit distance = 364.

Robust/Viterbi is auxiliary diagnostics only; it does not convert the failed strict recovery into a successful key recovery.

## Follow-up comparison answers

| Question | Answer from actual numbers |
|---|---|
| 1. for_paper strict key recovery? | Failed. `syntax_valid=True`, `strict_trace_exact=False`, `complete_key_exact=False`, predicted/reference ops `1537/1534`. |
| 2. original strict key recovery? | Failed. `syntax_valid=False`, first invalid op `127`, `complete_key_exact=False`, predicted/reference ops `1538/1536`. |
| 3. Did robust recover the true key? | No. for_paper robust exact `False` with bit accuracy `0.490234`; original robust exact `False` with bit accuracy `0.492188`. |
| 4. First failure stage? | Segmentation cardinality / trace-index alignment mismatch: for_paper `+3`, original `+2`. |
| 5. Is UMAP better than PCA/t-SNE? | No stable advantage. for_paper S0 UMAP `0.774236`, PCA `0.791802`, t-SNE `0.911516`; original S0 UMAP `0.728218`, PCA `0.786086`, t-SNE `0.775683`. |
| 6. Is HC better than K-Means/K-Medoids? | Not globally. for_paper S0 HC `0.774236` beats KMeans `0.684450` and KMedoids `0.688354`, but original KMeans `0.756827` beats S0 HC `0.728218`. |
| 7. Segmentation impact? | Large. for_paper S2 peakdistance reaches `0.976578` normalized edit similarity but still no exact key; original S0 remains better than S1/S2/S3 by this metric. |
| 8. Final SPA-GPT FPGA transfer verdict? | Failed as strict key recovery. The method runs, but the frozen predictions do not recover the real private key. |

- UMAP vs PCA/t-SNE: best embedding-control row by normalized edit similarity is E_tsne_for_paper (normalized_edit_similarity=0.911516). Compare exact values in `results/followup_paper_experiments/experiment_matrix.csv`; no embedding variant produced strict exact recovery.
- HC vs K-Means/K-Medoids: best clustering-control row by normalized edit similarity is C_kmeans_original (normalized_edit_similarity=0.756827). No clustering variant produced strict exact recovery.
- Segmentation methods: best segmentation-control row by normalized edit similarity is S2_peakdistance_for_paper (normalized_edit_similarity=0.976578). Segmentation choice changes operation count and edit distance, confirming segmentation is the first sensitive stage.
- Sliding window ratios: best window-ratio row by normalized edit similarity is W80_sliding_window_for_paper (normalized_edit_similarity=0.780742). W75 rows are locked S0 references, not reruns.

## Final transfer verdict

The SPA-GPT FPGA transfer failed as a strict key-recovery reproduction. The pipeline executes, but the frozen predictions do not strictly recover the real RSA private key.
