# Superseded fixed-reshape 1536-operation FPGA no-delay RSA rerun

Date: 2026-07-24

This report superseded the earlier 1534-operation interpretation for
`3-FPGA_noDelay_RSA.h5`. The old 1534-segment artifacts remain on disk as
historical records, but they are not the current main result.

2026-07-24 later update: this fixed-reshape `1536 x 2122` report is also
superseded by `docs/paper_exact_reproduction_report.md`, because `for_paper`
must be treated as a continuous trace and segmented with the paper sliding
method.

## Verified data semantics

- `/metadata/D` has shape `(128,)` and every byte is `0xF0`.
- The private exponent is 1024 bits of repeated `11110000`, with 512 one bits.
- The default RSA model uses every bit: each bit emits `S`, and each one bit
  then emits `M`.
- One `0xF0` byte emits `S,M,S,M,S,M,S,M,S,S,S,S`.
- Reference operation count is `1024 S + 512 M = 1536`.
- `/traces/FPGA_RSA_noDelay_for_paper` length is `3259392`, and
  `3259392 % 1536 == 0`, giving segment length `2122`.

## Main for_paper chain

Run:
`results/runs/20260724-180407-548863_paper_sliding_umap_hierarchical_s0`

- input dataset: `/traces/FPGA_RSA_noDelay_for_paper`
- prepared matrix: confirmed `1536 x 2122`
- reference operations: 1536
- preprocessing/features: per-segment z-score after fixed-length prepared
  reshape; private key not read
- UMAP: `n_neighbors=200`, `n_components=2`, metric `euclidean`; output
  shape `(1536, 2)`
- HC: hierarchical clustering, average linkage, Euclidean distance,
  `n_clusters=2`
- post-hoc best-permutation S/M operation accuracy: `0.5006510416666666`
- NMI: `0.0047501256032272225`
- strict recovered key length: `937`
- strict bit accuracy: `0.5026680896478122`
- complete strict key match: `false`
- robust Viterbi edit distance: `87`
- robust insertions/deletions/substitutions: `0 / 7 / 80`
- robust output length: `1024`, but this is auxiliary and is not a recovery
  success claim

Across the five prepared UMAP-HC seeds in the final rerun, the best-permutation
operation accuracy ranged from `0.5006510416666666` to `0.6647135416666667`;
all complete-key matches were `false`.

## Main original chain

Run:
`results/runs/20260724-181020-423641_paper_sliding_umap_hierarchical_s0`

- input dataset: `/traces/FPGA_RSA_noDelay_original`
- segmentation path: moving average, candidate peaks, paper-style fine sliding
  boundary refinement, then aligned segment extraction
- actual detected operations: `1619`
- reference operations: `1536`
- segment matrix: `1619 x 2122`
- UMAP: `n_neighbors=200`, `n_components=2`, metric `euclidean`; output
  shape `(1619, 2)`
- HC: hierarchical clustering, average linkage, Euclidean distance,
  `n_clusters=2`
- post-hoc best-permutation S/M operation accuracy: `0.5240885416666666`
- NMI: `0.008355088128571397`
- strict recovered key length: `1024`
- strict bit accuracy: `0.48828125`
- complete strict key match: `false`
- robust Viterbi edit distance: `448`
- robust insertions/deletions/substitutions: `365 / 0 / 83`
- robust output length: `1024`, auxiliary only

## Failure localization

The prepared `for_paper` chain validates the data shape and operation count,
but operation classification is already low after UMAP-HC and S/M mapping.
Therefore the first failing stage is not strict RSA decoding; it is before key
recovery, in the segment standardization / UMAP / hierarchical clustering /
cluster-to-S/M mapping portion.

The original chain additionally fails at segmentation: it detects 1619
operations, 83 more than the 1536-operation reference. Since the prepared chain
is also low, original segmentation is not the only problem; it is an additional
failure on top of the prepared-chain clustering/mapping failure.

## Final rerun artifacts

- summary CSV: `results/run_all_20260724-183539_summary.csv`
- summary JSON: `results/run_all_20260724-183539_summary.json`
- run list log: `logs/run-all-20260724-183539.out.log`
- oracle diagnostic directory: `results/diagnostic/20260724-183537`
