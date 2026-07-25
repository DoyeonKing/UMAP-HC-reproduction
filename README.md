# UMAP-HC reproduction package

This project is an isolated, auditable paper-description reimplementation of the UMAP-HC method from *A UMAP-based Clustering Side-Channel Analysis on Public-Key Cryptosystems*.

It is not official UMAP-HC source code. The available public materials provide the paper, one FPGA no-delay RSA H5 file, and simple H5 reader examples. The H5 file is read by absolute path from the original material directory; it is not copied into this project.

## Boundary

- Isolated project root: `D:\Desktop\资料准备\04_院校信息类\UMAP-HC-reproduction`
- Original read-only material root: `D:\Desktop\资料准备\04_院校信息类\02_北邮网安-孙绍飞`
- Configured H5 path: `D:\Desktop\资料准备\04_院校信息类\02_北邮网安-孙绍飞\SPA-GPT-reproduction\data\3-FPGA_noDelay_RSA.h5`
- Private-key dataset `/metadata/D` is not read by the unsupervised pipeline. It is read only by the explicit `evaluate` command.

## What is implemented

- H5 inventory and trace loading
- Trace plotting and preprocessing
- Equidistant, FindPeaks, and paper-style sliding segmentation
- Paper-style segment extension by appending following trace samples
- PCA, t-SNE, UMAP, and no-reduction embeddings
- K-Means, PAM-style K-Medoids, and hierarchical clustering
- Minority-cluster-to-multiply mapping
- Internal clustering metrics
- Explicit post-hoc RSA square/multiply evaluation
- Run manifests, logs, plots, saved intermediate arrays, and environment capture

## Main result

Current functional status: strict paper-method pipeline, including continuous-trace sliding segmentation, UMAP-HC, RSA key-bit output, and post-hoc evaluation.

Current FPGA no-delay RSA semantics:

- `/metadata/D` is 128 bytes of `0xF0`, i.e. 1024 bits of repeated `11110000`.
- The default RSA model does not skip the highest bit: every bit emits `S`, and a `1` bit then emits `M`.
- The reference operation sequence has 1536 operations: 1024 `S` plus 512 `M`.
- `/traces/FPGA_RSA_noDelay_for_paper` is a continuous one-dimensional trace. The exact divisibility `3259392 = 1536 x 2122` is not used as a segmentation rule.
- Older 1534-operation runs and the later fixed-reshape `1536 x 2122` runs are retained as superseded historical artifacts only and are not current main results.
- Current report: `docs/paper_exact_reproduction_report.md`.

The current FPGA H5 is not the smart-card RSA dataset used for the paper's reported RSA result. The paper reports about 99.8% RSA operation classification accuracy and NMI 0.9805 for a 1561-operation smart-card RSA scenario. On the available FPGA no-delay RSA H5, the main `paper_sliding + UMAP + hierarchical` five-seed run produced:

- operation accuracy mean: 0.6739
- operation accuracy best/worst: 0.8057 / 0.5385
- NMI mean: 0.1271
- key-bit prefix accuracy mean: 0.4969
- complete key recovery: false for all runs

These numbers are post-hoc evaluation numbers for the available H5 only. They do not reproduce the paper's RSA result.

## Quick run

Open Anaconda Prompt or PowerShell:

```powershell
Set-Location -LiteralPath "D:\Desktop\资料准备\04_院校信息类\UMAP-HC-reproduction"
.\.venv\Scripts\python.exe -m pytest
$env:NUMBA_CACHE_DIR="D:\Desktop\资料准备\04_院校信息类\UMAP-HC-reproduction\artifacts\cache\numba"
.\.venv\Scripts\umaphc.exe --config configs\fpga_no_delay_rsa.yaml run-all --evaluate --baselines --diagnostics
```

The main outputs are under `results\runs`, `results\manifest.csv`, `figures`, `artifacts`, and `docs`.

## Key documents

- `docs/00_reproducibility_audit.md`: public-material audit
- `docs/01_method_mapping.md`: paper-to-code mapping
- `docs/02_experiment_log.md`: commands, failures, diagnostics, and results
- `docs/03_results_comparison.md`: paper/current comparison
- `docs/04_limitations.md`: missing materials and conclusion boundary
- `docs/05_code_walkthrough.md`: code guide
- `docs/06_windows_anaconda_operation_guide.md`: Windows 11 + Anaconda manual
- `docs/07_reproduction_report.md`: final functional acceptance report
