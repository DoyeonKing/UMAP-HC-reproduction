# 06 Windows Anaconda Operation Guide

This guide assumes Windows 11 and Anaconda Prompt or PowerShell.

## 1. Directory layout

Keep the original material directory read-only:

```text
D:\Desktop\资料准备\04_院校信息类\02_北邮网安-孙绍飞
```

Run all reproduction work inside:

```text
D:\Desktop\资料准备\04_院校信息类\UMAP-HC-reproduction
```

Do not copy the large H5. The YAML config points to its absolute path.

## 2. Open a shell

Open Anaconda Prompt from the Start menu, or open PowerShell. Then run:

```powershell
Set-Location -LiteralPath "D:\Desktop\资料准备\04_院校信息类\UMAP-HC-reproduction"
```

Reads: project directory. Generates: nothing.

## 3. Create and activate environment

If rebuilding from scratch:

```powershell
conda create -y -n umap-hc-repro python=3.11
conda activate umap-hc-repro
python -m pip install --disable-pip-version-check -r requirements.txt
python -m pip install --disable-pip-version-check --no-deps -e .
```

Reads: `requirements.txt`, `pyproject.toml`. Generates: conda environment and editable package metadata. Correct output: successful installs and no dependency conflicts.

For the existing local `.venv` used in this run:

```powershell
.\.venv\Scripts\python.exe -m pip check
```

Correct output: `No broken requirements found.`

## 4. Set UMAP cache

```powershell
$env:NUMBA_CACHE_DIR="D:\Desktop\资料准备\04_院校信息类\UMAP-HC-reproduction\artifacts\cache\numba"
```

Reads: nothing. Generates: cache files during UMAP runs. This avoids Numba trying to cache outside the project.

## 5. Check H5 contents

```powershell
.\.venv\Scripts\umaphc.exe --config configs\fpga_no_delay_rsa.yaml inspect
```

Reads: configured H5 only. Generates: `artifacts\audit\h5_inventory_cli.json`. Runtime: a few seconds. If it fails, first check `data.h5_path` in the YAML.

## 6. Plot trace

```powershell
.\.venv\Scripts\umaphc.exe --config configs\fpga_no_delay_rsa.yaml plot --start 0 --stop 50000
```

Reads: configured trace dataset. Generates: `figures\configured_trace.png`. Runtime: a few seconds.

## 7. Run stages

Preprocess:

```powershell
.\.venv\Scripts\umaphc.exe --config configs\fpga_no_delay_rsa.yaml preprocess
```

Segment:

```powershell
.\.venv\Scripts\umaphc.exe --config configs\fpga_no_delay_rsa.yaml segment
```

Embed:

```powershell
.\.venv\Scripts\umaphc.exe --config configs\fpga_no_delay_rsa.yaml embed
```

Cluster:

```powershell
.\.venv\Scripts\umaphc.exe --config configs\fpga_no_delay_rsa.yaml cluster
```

Each command creates a timestamped directory under `results\runs`. Correct output is the run directory path. Check `run.log` inside the directory if a command fails.

## 8. Run one full experiment

```powershell
$env:NUMBA_CACHE_DIR="D:\Desktop\资料准备\04_院校信息类\UMAP-HC-reproduction\artifacts\cache\numba"
.\.venv\Scripts\umaphc.exe --config configs\fpga_no_delay_rsa.yaml run --seed 0
```

Reads: H5 and config. Generates: boundaries, segment matrix, embedding, clusters, figures, logs, metrics, and manifest row. Runtime: about 30-90 seconds on this machine.

## 9. Run baselines and all seeds

```powershell
$env:NUMBA_CACHE_DIR="D:\Desktop\资料准备\04_院校信息类\UMAP-HC-reproduction\artifacts\cache\numba"
.\.venv\Scripts\umaphc.exe --config configs\fpga_no_delay_rsa.yaml run-all --evaluate --baselines --diagnostics
```

Reads: H5 and, during the final explicit evaluation stage only, `/metadata/D`. Generates: 9 run directories plus `results\manifest.csv`. Runtime: several minutes.

## 10. Evaluate a frozen run

```powershell
.\.venv\Scripts\umaphc.exe --config configs\fpga_no_delay_rsa.yaml evaluate "D:\Desktop\资料准备\04_院校信息类\UMAP-HC-reproduction\results\runs\<run_id>"
```

Reads: frozen `predicted_operations.npy` and H5 `/metadata/D`. Generates: `metrics_external.json`. This command must not be used for parameter tuning unless explicitly labeled as supervised analysis.

## 11. Summarize outputs

```powershell
.\.venv\Scripts\python.exe scripts\summarize_runs.py logs\run-all-20260723-191824.out.log --output-prefix results\run_all_20260723_191824_summary
```

Generates: summary CSV and JSON. Correct output includes `main_count: 5`.

## 12. Run tests

```powershell
$env:NUMBA_CACHE_DIR="D:\Desktop\资料准备\04_院校信息类\UMAP-HC-reproduction\artifacts\cache\numba"
.\.venv\Scripts\python.exe -m pytest
```

Correct output: `13 passed`. Warnings from third-party libraries are acceptable if tests pass.

## 13. Common failures

- H5 path error: check `configs\fpga_no_delay_rsa.yaml`.
- UMAP appears stuck: confirm `NUMBA_CACHE_DIR` points inside this project.
- Very large segment matrix: check `segmentation.alignment.target` and `max_target_length`.
- Shape mismatch during evaluation: predicted operations and derived labels have different counts; do not force-match them silently.

## 14. One-command full rerun

```powershell
Set-Location -LiteralPath "D:\Desktop\资料准备\04_院校信息类\UMAP-HC-reproduction"
$env:NUMBA_CACHE_DIR="D:\Desktop\资料准备\04_院校信息类\UMAP-HC-reproduction\artifacts\cache\numba"
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\umaphc.exe --config configs\fpga_no_delay_rsa.yaml run-all --evaluate --baselines --diagnostics
```
