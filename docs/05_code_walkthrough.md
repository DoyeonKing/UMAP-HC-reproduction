# 05 Code Walkthrough

| File | Purpose | Main inputs | Main outputs |
|---|---|---|---|
| `src/umaphc/config.py` | Load and validate YAML config and boundary invariants | config path | config dict |
| `src/umaphc/io.py` | H5 inspection, trace loading, gated private-key access | H5 absolute path | trace arrays, inventory JSON data |
| `src/umaphc/preprocessing.py` | Moving average, centering, scaling | raw trace | processed trace |
| `src/umaphc/segmentation.py` | Equidistant, FindPeaks, and paper sliding segmentation | processed trace and segmentation config | segment boundaries and diagnostics |
| `src/umaphc/features.py` | Segment alignment and feature matrix construction | trace and boundaries | `n_segments x n_features` matrix |
| `src/umaphc/embedding.py` | None/PCA/t-SNE/UMAP embedding | feature matrix | low-dimensional embedding |
| `src/umaphc/clustering.py` | K-Means, K-Medoids, hierarchical clustering, minority mapping | embedding | cluster labels and predicted operations |
| `src/umaphc/evaluation.py` | Internal metrics and explicit post-hoc external evaluation | clusters and optional private-key-derived labels | accuracy, NMI, ARI, key-recovery diagnostics |
| `src/umaphc/recovery.py` | Cluster-to-S/M mapping, strict RSA parsing, robust RSA parsing, recovered key-bit/hex output | cluster labels or S/M sequence | operation arrays, recovered bits, recovered hex, edit diagnostics |
| `src/umaphc/plotting.py` | Trace, segmentation, length, embedding, dendrogram figures | arrays | PNG figures |
| `src/umaphc/experiment.py` | End-to-end run orchestration and manifest writing | config | run directory |
| `src/umaphc/cli.py` | Command-line interface | CLI args | inspect/plot/run/evaluate outputs |
| `scripts/summarize_runs.py` | Aggregate run outputs | run-list log | summary CSV/JSON |
| `scripts/build_report_assets.py` | Build final report figures and visualization manifest | latest run-all summary | trace figures, comparison charts, visualization manifest |
| `tests/test_core.py` | Unit and synthetic pipeline tests | synthetic H5 | pytest results |

## Important parameters

- `segmentation.expected_count`: number of operation segments to produce.
- `segmentation.rough.peak_distance`: minimum distance between rough peaks.
- `segmentation.fine.left_range/right_range/window_size`: search ranges for Eq. (11)-(15)-style refinement.
- `segmentation.alignment.target`: feature length. Current main config uses 2122 to avoid a trailing outlier driving allocation.
- `embedding.n_neighbors`: UMAP neighbor count. RSA paper setting is 200.
- `embedding.random_state`: UMAP seed. Five seeds are reported.
- `clustering.linkage/metric`: current HC uses average linkage and Euclidean distance.

Changing segmentation parameters changes which trace samples define each operation. Changing UMAP seed can materially change clusters. Changing the minority mapping would be label semantics, not model training; it must stay post-clustering.
