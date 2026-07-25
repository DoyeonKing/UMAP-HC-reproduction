from __future__ import annotations

import csv
import json
from pathlib import Path

import pandas as pd

from umaphc.config import load_config
from umaphc.io import load_trace
from umaphc.plotting import plot_metrics_bar, plot_trace


def main() -> int:
    project = Path.cwd()
    config = load_config(project / "configs" / "fpga_no_delay_rsa.yaml")
    figures = project / "figures"
    figures.mkdir(parents=True, exist_ok=True)

    original = load_trace(config["data"]["h5_path"], config["data"]["original_dataset"])
    for_paper = load_trace(config["data"]["h5_path"], config["data"]["trace_dataset"])
    plot_trace(original, figures / "original_trace_full.png", title="Original H5 trace")
    plot_trace(for_paper, figures / "for_paper_trace_full.png", title="for_paper H5 trace")

    summary_csv = sorted((project / "results").glob("run_all_20260723-*_summary.csv"))[-1]
    rows = pd.read_csv(summary_csv)
    labels = [f"{r.segmentation}+{r.embedding}+{r.clustering}" for r in rows.itertuples()]
    plot_metrics_bar(
        labels,
        rows["operation_accuracy"].astype(float).tolist(),
        figures / "all_baseline_operation_accuracy.png",
        title="Operation accuracy for main and baseline runs",
        ylabel="Post-hoc operation accuracy",
    )
    main = rows[rows["role"] == "main_multiseed"].copy()
    seed_labels = [f"seed {int(seed)}" for seed in main["seed"]]
    plot_metrics_bar(
        seed_labels,
        main["operation_accuracy"].astype(float).tolist(),
        figures / "umap_seed_stability_operation_accuracy.png",
        title="UMAP seed stability",
        ylabel="Post-hoc operation accuracy",
    )

    sample_run = Path(main.iloc[0]["output_dir"])
    manifest_rows = [
        ("original full trace", figures / "original_trace_full.png"),
        ("for_paper full trace", figures / "for_paper_trace_full.png"),
        ("rough smoothed/candidate peak overlay", sample_run / "rough_peak_overlay.png"),
        ("candidate peak overlay", sample_run / "rough_peak_overlay.png"),
        ("local fine segmentation windows", sample_run / "fine_window_00_peak_215.png"),
        ("gradient and boundary localization", sample_run / "fine_window_01_peak_488855.png"),
        ("final segmentation boundary overlay", sample_run / "segmentation.png"),
        ("segment length distribution", sample_run / "segment_lengths.png"),
        ("operation waveform overlay", sample_run / "segment_waveform_overlay_by_recovered_operation.png"),
        ("PCA result", rows[rows["embedding"] == "pca"].iloc[0]["output_dir"] + "\\embedding_clusters.png"),
        ("t-SNE result", rows[rows["embedding"] == "tsne"].iloc[0]["output_dir"] + "\\embedding_clusters.png"),
        ("UMAP result", sample_run / "embedding_clusters.png"),
        ("HC dendrogram", sample_run / "dendrogram.png"),
        ("UMAP + HC clusters", sample_run / "embedding_clusters.png"),
        ("post-hoc true-label embedding", sample_run / "embedding_posthoc_true_operations.png"),
        ("raw recovered S/M sequence", sample_run / "operation_sequence_grammar.png"),
        ("oracle/post-hoc S/M sequence", sample_run / "operation_sequence_oracle_posthoc.png"),
        ("recovered key bit correctness", sample_run / "recovered_key_robust_bit_correctness.png"),
        ("baseline metric comparison", figures / "all_baseline_operation_accuracy.png"),
        ("multi-seed stability", figures / "umap_seed_stability_operation_accuracy.png"),
    ]
    manifest_path = project / "figures" / "visualization_manifest.csv"
    with manifest_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["item", "path", "exists"])
        writer.writeheader()
        for item, path in manifest_rows:
            path_obj = Path(path)
            writer.writerow({"item": item, "path": str(path_obj), "exists": path_obj.exists()})
    (project / "figures" / "visualization_manifest.json").write_text(
        json.dumps(
            [{"item": item, "path": str(Path(path)), "exists": Path(path).exists()} for item, path in manifest_rows],
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
        newline="\n",
    )
    print(manifest_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
