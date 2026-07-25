# 01 Method Mapping

This project is a reimplementation from the UMAP-HC paper description, not an
execution of official UMAP-HC source code.

| Paper step | Evidence | Code |
|---|---|---|
| Full trace input | Paper Fig. 3 and Sec. III use one complete public-key operation trace | `umaphc.io.load_trace` |
| Rough segmentation | Paper Sec. III-A: moving average and peak detection | `umaphc.segmentation.findpeak_segmentation` |
| Fine sliding segmentation | Paper Eq. (11)-(15): left/right transition search and midpoint boundary | `umaphc.segmentation.refine_boundary`, `sliding_segmentation` |
| Segment length handling | Paper says short segments are extended with following operation trace, not zero padding | `umaphc.features.extract_aligned_segments(method="paper_append_next")` |
| UMAP embedding | Paper Algorithm 2 and RSA setting: 2D, 200 neighbors, Euclidean graph distance | `umaphc.embedding.embed_segments(method="umap")` |
| Hierarchical clustering | Paper Sec. III-C; ECC-dummy explicitly states average linkage + Euclidean | `umaphc.clustering.cluster_embedding(method="hierarchical")` |
| Cluster interpretation | Paper Sec. III-C: minority cluster maps to multiply/add | `umaphc.clustering.minority_operation_mapping` |
| RSA operation labels | Public H5 has `/metadata/D`; used only for post-hoc evaluation | `umaphc.evaluation.rsa_square_multiply_labels` |
| Metrics | Paper reports operation accuracy and NMI | `umaphc.evaluation.evaluate_operations` |

## Engineering choices, not paper claims

- `min_dist=0.1` / UMAP library defaults are implementation choices because the paper does not report these internal values.
- `random_state` is fixed for reproducibility because the paper does not publish seeds.
- Main segmentation uses `expected_count: null`; rough peak detection and fine segmentation must output the detected count without receiving 1536 or 1534.
- Main segment length unification uses `alignment.target=max`, i.e. the maximum detected segment length. The last-segment completion policy is an implementation choice when there are insufficient following samples.
- `3259392 = 1536 × 2122` is only a divisibility fact. It is not used as a fixed operation matrix.
- SPA-GPT provenance says `original` has post-hoc reference count 1536 and `for_paper` has post-hoc reference count 1534 after removing the first two operations. These numbers are evaluation-stage references only.

## Label policy

The prediction pipeline never reads `/metadata/D` values. It audits only H5
paths, shapes, dtypes, and attributes, then writes prediction artifacts and
SHA256 hashes. The explicit evaluation stage reopens the H5, verifies the
prediction manifest, reads `/metadata/D`, and computes post-hoc metrics.
