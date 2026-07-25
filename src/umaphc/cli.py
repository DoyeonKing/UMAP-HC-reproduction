from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path

import yaml
import numpy as np

from .config import load_config, with_overrides
from .experiment import (
    diagnose_existing_runs,
    evaluate_run,
    evaluate_run_from_saved_config,
    run_experiment,
    run_oracle_diagnostics,
)
from .io import inspect_h5, load_trace
from .plotting import plot_trace
from .provenance import write_json


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="UMAP-HC paper-description reimplementation")
    parser.add_argument("--config", default="configs/fpga_no_delay_rsa.yaml")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("inspect", help="Audit the configured H5 file")
    plot = sub.add_parser("plot", help="Plot the configured trace")
    plot.add_argument("--start", type=int, default=0)
    plot.add_argument("--stop", type=int)
    for name, stage in [
        ("preprocess", "preprocess"),
        ("segment", "segment"),
        ("features", "features"),
        ("embed", "embed"),
        ("cluster", "cluster"),
    ]:
        stage_parser = sub.add_parser(name, help=f"Run through {stage} stage")
        stage_parser.add_argument("--source", choices=["for_paper", "original"])
        stage_parser.set_defaults(stop_after=stage)
    run = sub.add_parser("run", help="Run one unsupervised experiment")
    run.add_argument("--seed", type=int)
    run.add_argument("--source", choices=["for_paper", "original"])
    run.add_argument("--segmentation", choices=["equidistant", "findpeaks", "peakdistance", "paper_sliding"])
    run.add_argument("--embedding", choices=["none", "pca", "tsne", "umap"])
    run.add_argument("--clustering", choices=["kmeans", "kmedoids", "hierarchical"])
    run.add_argument("--linkage", choices=["single", "complete", "average", "ward"])
    run.add_argument("--alignment", choices=["paper_append_next", "zero_pad", "crop", "center_crop", "resample"])
    run.add_argument("--alignment-target")
    evaluate = sub.add_parser("evaluate", help="Post-hoc evaluation; explicitly reads the private key")
    evaluate.add_argument("run_dir")
    diagnose = sub.add_parser("diagnose-existing", help="Phase-A diagnostics over saved run artifacts; does not rerun UMAP")
    diagnose.add_argument("run_dir", nargs="+")
    baselines = sub.add_parser("baselines", help="Run the required baseline/ablation combinations")
    baselines.add_argument("--seed", type=int, default=0)
    all_parser = sub.add_parser("run-all", help="Run main multi-seed study and required baselines")
    all_parser.add_argument("--evaluate", action="store_true", help="After freezing runs, evaluate with key labels")
    all_parser.add_argument("--baselines", action="store_true", help="Run the eight required baseline/ablation combinations")
    all_parser.add_argument("--diagnostics", action="store_true", help="Run oracle-labeled diagnostic checks after experiments")
    exact = sub.add_parser("paper-exact", help="Run the strict paper-method chains for for_paper and original")
    exact.add_argument("--seed", type=int, default=0)
    return parser


def _overridden(config: dict, args: argparse.Namespace) -> dict:
    overrides = {}
    for name in ("segmentation", "embedding", "clustering"):
        value = getattr(args, name, None)
        if value:
            overrides[f"{name}.method"] = value
    if getattr(args, "linkage", None):
        overrides["clustering.linkage"] = args.linkage
        if args.linkage == "ward":
            overrides["clustering.metric"] = "euclidean"
    if getattr(args, "alignment", None):
        overrides["segmentation.alignment.method"] = args.alignment
    if getattr(args, "alignment_target", None):
        target = args.alignment_target
        overrides["segmentation.alignment.target"] = int(target) if str(target).isdigit() else target
    return with_overrides(config, **overrides) if overrides else config


def _source_config(config: dict, source: str | None) -> dict:
    if source in (None, "for_paper"):
        return with_overrides(
            config,
            **{
                "data.trace_dataset": config["data"]["trace_dataset"],
                "data.trace_role": "for_paper_continuous",
                "segmentation.expected_count": None,
                "segmentation.rough.selection": "all_candidates",
                "segmentation.alignment.target": "max",
                "features.standardize": "none",
                "evaluation.drop_leading_operations": 2,
                "evaluation.reference_semantics_confirmed": False,
                "recovery.prepend_msb_one": False,
            },
        )
    if source == "original":
        return with_overrides(
            config,
            **{
                "data.trace_dataset": config["data"]["original_dataset"],
                "data.trace_role": "original",
                "preprocess.smoothing_window": 1,
                "segmentation.expected_count": None,
                "segmentation.rough.smoothing_window": 101,
                "segmentation.rough.selection": "all_candidates",
                "segmentation.alignment.target": "max",
                "features.standardize": "none",
                "evaluation.drop_leading_operations": 0,
                "evaluation.reference_semantics_confirmed": False,
                "recovery.prepend_msb_one": False,
            },
        )
    raise ValueError(f"Unknown source: {source}")


def _baseline_configs(config: dict) -> list[tuple[str, dict]]:
    return [
        ("traditional_pca_kmeans", with_overrides(config, **{"segmentation.method": "equidistant", "embedding.method": "pca", "clustering.method": "kmeans"})),
        ("findpeaks_pca_kmeans", with_overrides(config, **{"segmentation.method": "findpeaks", "embedding.method": "pca", "clustering.method": "kmeans"})),
        ("peakdistance_pca_hc", with_overrides(config, **{"segmentation.method": "peakdistance", "embedding.method": "pca", "clustering.method": "hierarchical"})),
        ("sliding_pca_hc", with_overrides(config, **{"segmentation.method": "paper_sliding", "embedding.method": "pca", "clustering.method": "hierarchical"})),
        ("sliding_tsne_hc", with_overrides(config, **{"segmentation.method": "paper_sliding", "embedding.method": "tsne", "clustering.method": "hierarchical"})),
        ("sliding_umap_kmeans", with_overrides(config, **{"segmentation.method": "paper_sliding", "embedding.method": "umap", "clustering.method": "kmeans"})),
        ("sliding_umap_kmedoids", with_overrides(config, **{"segmentation.method": "paper_sliding", "embedding.method": "umap", "clustering.method": "kmedoids"})),
        ("sliding_umap_hc", with_overrides(config, **{"segmentation.method": "paper_sliding", "embedding.method": "umap", "clustering.method": "hierarchical"})),
    ]


def _original_ablation_configs(config: dict) -> list[tuple[str, dict]]:
    original = _source_config(config, "original")
    return [
        ("original_sliding_pca_hc", with_overrides(original, **{"embedding.method": "pca", "clustering.method": "hierarchical"})),
        ("original_sliding_umap_kmeans", with_overrides(original, **{"embedding.method": "umap", "clustering.method": "kmeans"})),
        ("original_sliding_umap_hc", with_overrides(original, **{"embedding.method": "umap", "clustering.method": "hierarchical"})),
    ]


def _write_run_all_artifacts(config: dict, runs: list[Path], *, main_count: int) -> tuple[Path, Path]:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    project_root = Path(config["project"]["root"])
    log_path = project_root / "logs" / f"run-all-{stamp}.out.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text("\n".join(str(run) for run in runs) + "\n", encoding="utf-8", newline="\n")
    rows = []
    for index, run in enumerate(runs):
        summary = json.loads((run / "run_summary.json").read_text(encoding="utf-8"))
        internal = json.loads((run / "metrics_internal.json").read_text(encoding="utf-8")) if (run / "metrics_internal.json").exists() else {}
        external = json.loads((run / "metrics_external.json").read_text(encoding="utf-8")) if (run / "metrics_external.json").exists() else {}
        saved_config = yaml.safe_load((run / "config.yaml").read_text(encoding="utf-8"))
        feature_meta = json.loads((run / "feature_metadata.json").read_text(encoding="utf-8")) if (run / "feature_metadata.json").exists() else {}
        segment_diag = json.loads((run / "segmentation_diagnostics.json").read_text(encoding="utf-8")) if (run / "segmentation_diagnostics.json").exists() else {}
        embedding_meta = json.loads((run / "embedding_metadata.json").read_text(encoding="utf-8")) if (run / "embedding_metadata.json").exists() else {}
        oracle = external.get("oracle_posthoc") or {}
        oracle_external = oracle.get("external", {})
        strict_eval = external.get("strict_key_eval", {})
        strict_recovery = external.get("strict_recovery", {})
        robust_recovery = external.get("robust_recovery", {})
        rows.append(
            {
                "experiment_id": run.name,
                "role": "main_multiseed" if index < main_count else "baseline_ablation",
                "seed": summary.get("seed"),
                "trace_role": saved_config["data"].get("trace_role"),
                "trace_dataset": saved_config["data"].get("trace_dataset"),
                "feature_source": feature_meta.get("alignment"),
                "segment_count": feature_meta.get("n_segments"),
                "segment_features": feature_meta.get("n_features"),
                "reference_operation_count": external.get("reference_operation_count"),
                "detected_operation_count": segment_diag.get("detected_operation_count", segment_diag.get("returned_count")),
                "segment_length_min": segment_diag.get("length_min", feature_meta.get("length_min")),
                "segment_length_median": segment_diag.get("length_median"),
                "segment_length_max": segment_diag.get("length_max", feature_meta.get("length_max")),
                "segmentation": saved_config["segmentation"]["method"],
                "embedding": saved_config["embedding"]["method"],
                "clustering": saved_config["clustering"]["method"],
                "umap_n_neighbors": embedding_meta.get("n_neighbors"),
                "umap_n_components": embedding_meta.get("n_components"),
                "umap_metric": embedding_meta.get("metric"),
                "umap_init": embedding_meta.get("init"),
                "embedding_shape": str(tuple(np.load(run / "embedding.npy").shape)) if (run / "embedding.npy").exists() else "",
                "hc_linkage": saved_config["clustering"].get("linkage"),
                "hc_metric": saved_config["clustering"].get("metric"),
                "hc_n_clusters": saved_config["clustering"].get("n_clusters"),
                "cluster_sizes": internal.get("cluster_sizes"),
                "status": summary.get("status"),
                "silhouette": internal.get("silhouette"),
                "davies_bouldin": internal.get("davies_bouldin"),
                "calinski_harabasz": internal.get("calinski_harabasz"),
                "paper_comparable": external.get("paper_comparable"),
                "same_dataset_as_umaphc_paper": external.get("same_dataset_as_umaphc_paper"),
                "method_transfer_experiment": external.get("method_transfer_experiment"),
                "trace_reference_count_confirmed": external.get("trace_reference_count_confirmed"),
                "trace_reference_count_match": external.get("trace_reference_count_match"),
                "operation_index_alignment_confirmed": external.get("operation_index_alignment_confirmed"),
                "reference_bit_order_confirmed": external.get("reference_bit_order_confirmed"),
                "index_alignment_valid": external.get("index_alignment_valid"),
                "count_delta": external.get("count_delta"),
                "prefix_aligned_diagnostic_accuracy": external.get("prefix_aligned_diagnostic_accuracy"),
                "frequency_mapping_accuracy": external.get("frequency_mapping_accuracy"),
                "paper_mapping_operation_accuracy": external.get("operation_accuracy"),
                "best_permutation_operation_accuracy": external.get(
                    "best_permutation_accuracy",
                    oracle_external.get("best_permutation_accuracy", oracle_external.get("operation_accuracy")),
                ),
                "nmi": external.get("nmi"),
                "ari": external.get("ari"),
                "strict_key_length": external.get("strict_recovery", {}).get("recovered_key_length"),
                "strict_key_accuracy": strict_eval.get("bit_accuracy_prefix_aligned"),
                "strict_complete_key_exact": strict_eval.get("complete_key_exact"),
                "robust_key_length": external.get("robust_recovery", {}).get("recovered_key_length"),
                "robust_key_accuracy": external.get("robust_key_eval", {}).get("bit_accuracy_prefix_aligned"),
                "robust_edit_distance": robust_recovery.get("edit_distance"),
                "robust_insertions": robust_recovery.get("insertions"),
                "robust_deletions": robust_recovery.get("deletions"),
                "robust_substitutions": robust_recovery.get("substitutions"),
                "complete_key_exact": external.get("complete_key_exact"),
                "output_dir": str(run),
            }
        )
    summary_path = project_root / "results" / f"run_all_{stamp}_summary.csv"
    with summary_path.open("w", encoding="utf-8-sig", newline="") as handle:
        fieldnames = list(rows[0].keys()) if rows else []
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    aggregate = {"run_log": str(log_path), "summary_csv": str(summary_path), "run_count": len(runs), "main_count": main_count}
    (project_root / "results" / f"run_all_{stamp}_summary.json").write_text(
        json.dumps(aggregate, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n"
    )
    return log_path, summary_path


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    config = load_config(args.config)
    if args.command == "inspect":
        result = inspect_h5(config["data"]["h5_path"])
        output = Path(config["project"]["root"]) / "artifacts" / "audit" / "h5_inventory_cli.json"
        write_json(result, output)
        print(output)
        return 0
    if args.command == "plot":
        trace = load_trace(config["data"]["h5_path"], config["data"]["trace_dataset"])
        output = Path(config["project"]["root"]) / "figures" / "configured_trace.png"
        plot_trace(trace, output, start=args.start, stop=args.stop, title="Configured FPGA no-delay RSA trace")
        print(output)
        return 0
    if args.command in {"preprocess", "segment", "embed", "cluster"}:
        output = run_experiment(
            _source_config(config, getattr(args, "source", None)),
            stop_after=args.stop_after,
            notes=f"stage command: {args.command}",
        )
        print(output)
        return 0
    if args.command == "features":
        output = run_experiment(
            _source_config(config, getattr(args, "source", None)),
            stop_after=args.stop_after,
            notes=f"stage command: {args.command}",
        )
        print(output)
        return 0
    if args.command == "run":
        output = run_experiment(_overridden(_source_config(config, args.source), args), seed=args.seed)
        print(output)
        return 0
    if args.command == "evaluate":
        print(json.dumps(evaluate_run_from_saved_config(args.run_dir), ensure_ascii=False, indent=2))
        return 0
    if args.command == "diagnose-existing":
        output = diagnose_existing_runs(args.run_dir, config=config)
        print(output)
        return 0
    if args.command == "baselines":
        for name, baseline in _baseline_configs(config):
            output = run_experiment(baseline, seed=args.seed, notes=f"required baseline: {name}")
            print(name, output)
        return 0
    if args.command == "run-all":
        runs = []
        prepared = _source_config(config, "for_paper")
        for seed in prepared["runtime"]["seeds"]:
            run = run_experiment(prepared, seed=int(seed), notes="label-isolated locked rerun: for_paper continuous")
            runs.append(run)
        runs.append(run_experiment(_source_config(config, "original"), seed=0, notes="original full raw-trace sliding chain"))
        if args.baselines:
            for name, baseline in _baseline_configs(prepared):
                runs.append(run_experiment(baseline, seed=0, notes=f"required baseline: {name}"))
            for name, baseline in _original_ablation_configs(config):
                runs.append(run_experiment(baseline, seed=0, notes=f"original ablation: {name}"))
        if args.evaluate:
            for run in runs:
                evaluate_run_from_saved_config(run)
        if args.diagnostics:
            diagnostic_dir = run_oracle_diagnostics(config, runs)
            print("diagnostics", diagnostic_dir)
        run_log, summary_csv = _write_run_all_artifacts(config, runs, main_count=len(prepared["runtime"]["seeds"]))
        print("run_log", run_log)
        print("summary_csv", summary_csv)
        for run in runs:
            print(run)
        return 0
    if args.command == "paper-exact":
        runs = []
        for source in ("for_paper", "original"):
            source_config = _source_config(config, source)
            run = run_experiment(source_config, seed=args.seed, notes=f"strict paper-method chain: {source}")
            evaluate_run(source_config, run)
            runs.append(run)
        run_log, summary_csv = _write_run_all_artifacts(config, runs, main_count=len(runs))
        print("run_log", run_log)
        print("summary_csv", summary_csv)
        for run in runs:
            print(run)
        return 0
    raise AssertionError(args.command)


if __name__ == "__main__":
    raise SystemExit(main())
