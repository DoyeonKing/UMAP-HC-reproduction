from __future__ import annotations

import csv
import json
import logging
import random
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import silhouette_score
from sklearn.model_selection import StratifiedKFold, cross_val_score

from .clustering import cluster_embedding, minority_operation_mapping
from .config import dump_config, validate_config
from .embedding import embed_segments
from .evaluation import (
    evaluate_operations,
    internal_metrics,
    rsa_square_multiply_labels,
)
from .features import extract_aligned_segments, standardize_segment_matrix
from .io import inspect_h5, load_private_key_for_evaluation, load_trace, sha256_file
from .plotting import (
    plot_dendrogram,
    plot_embedding,
    plot_boundary_distance_histogram,
    plot_cluster_median_waveforms,
    plot_fine_boundary_window,
    plot_key_bit_comparison,
    plot_length_distribution,
    plot_operation_sequence,
    plot_peak_overlay,
    plot_segment_overlays,
    plot_segmentation,
    plot_trace,
)
from .preprocessing import preprocess_trace
from .provenance import environment_info, write_json
from .recovery import compare_key_bits, map_clusters_minority, map_clusters_oracle, robust_square_multiply_decode, strict_square_multiply_decode
from .segmentation import _peak_signal, _prefix_sum, _transition_scores_from_prefix, refine_boundary, segment_from_config


STAGES = ["load", "preprocess", "segment", "features", "embed", "cluster"]
MANIFEST_FIELDS = [
    "experiment_id", "timestamp_utc", "config", "seed", "output_dir", "metrics", "status", "duration_sec", "notes"
]


def _logger(run_dir: Path) -> logging.Logger:
    logger = logging.getLogger(f"umaphc.{run_dir.name}")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    handler = logging.FileHandler(run_dir / "run.log", encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logger.addHandler(handler)
    return logger


def _append_manifest(project_root: Path, row: dict[str, Any]) -> None:
    manifest = project_root / "results" / "manifest.csv"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    exists = manifest.exists()
    with manifest.open("a", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_FIELDS)
        if not exists:
            writer.writeheader()
        writer.writerow({key: row.get(key, "") for key in MANIFEST_FIELDS})


def _run_id(config: dict, seed: int) -> str:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    return f"{stamp}_{config['segmentation']['method']}_{config['embedding']['method']}_{config['clustering']['method']}_s{seed}"


def _write_segment_table(run_dir: Path, boundaries: np.ndarray) -> None:
    with (run_dir / "segments_table.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["segment_index", "start", "end", "length"])
        writer.writeheader()
        for index, (start, end) in enumerate(zip(boundaries[:-1], boundaries[1:])):
            writer.writerow(
                {
                    "segment_index": index,
                    "start": int(start),
                    "end": int(end),
                    "length": int(end - start),
                }
            )


def _write_fine_details_table(run_dir: Path, details: list[dict[str, int | float]]) -> None:
    if not details:
        return
    fieldnames = ["segment_index", "lambda_i", "alpha_i", "beta_previous", "s_i", "segment_start", "segment_end", "segment_length"]
    with (run_dir / "fine_boundaries_table.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for index, detail in enumerate(details):
            row = {"segment_index": index}
            row.update({key: detail.get(key, "") for key in fieldnames if key != "segment_index"})
            writer.writerow(row)


def _write_operation_outputs(
    run_dir: Path,
    cluster_labels: np.ndarray,
    *,
    expected_bits: int,
    prepend_msb_one: bool,
    max_observed_per_bit: int,
) -> dict[str, Any]:
    mappings = {
        "minority": map_clusters_minority(cluster_labels),
    }
    output: dict[str, Any] = {}
    for name, mapping in mappings.items():
        np.save(run_dir / f"operations_{name}.npy", mapping.operations)
        strict = strict_square_multiply_decode(
            mapping.operations,
            expected_bits=None,
            prepend_msb_one=prepend_msb_one,
        )
        robust = robust_square_multiply_decode(
            mapping.operations,
            expected_bits=expected_bits,
            prepend_msb_one=prepend_msb_one,
            max_observed_per_bit=max_observed_per_bit,
        )
        write_json(strict.to_dict(), run_dir / f"recovered_key_{name}_strict.json")
        write_json(robust.to_dict(), run_dir / f"recovered_key_{name}_robust.json")
        plot_operation_sequence(
            mapping.operations,
            run_dir / f"operation_sequence_{name}.png",
            title=f"S/M operation sequence ({name})",
        )
        output[name] = {
            "mapping_name": mapping.name,
            "cluster_mapping": mapping.mapping,
            "score": mapping.score,
            "reads_private_key": mapping.reads_private_key,
            "strict": strict.to_dict(),
            "robust": robust.to_dict(),
            "strict_decode_scope": "trace_observed_prediction_without_D",
            "robust_decode_scope": "diagnostic_auxiliary_prior_without_D",
            "robust_expected_bits_prior": expected_bits,
        }
    np.save(run_dir / "predicted_operations.npy", mappings["minority"].operations)
    write_json(output, run_dir / "operation_mapping.json")
    return output


def _write_prediction_manifest(run_dir: Path) -> dict[str, Any]:
    tracked = [
        "h5_audit_prediction.json",
        "config.yaml",
        "trace_shape.npy",
        "preprocessed.npy",
        "boundaries.npy",
        "rough_positions.npy",
        "segments.npy",
        "feature_metadata.json",
        "embedding.npy",
        "embedding_metadata.json",
        "cluster_labels.npy",
        "clustering_metadata.json",
        "operations_minority.npy",
        "predicted_operations.npy",
        "operation_mapping.json",
        "recovered_key_minority_strict.json",
        "recovered_key_minority_robust.json",
        "metrics_internal.json",
    ]
    files = {}
    for name in tracked:
        path = run_dir / name
        if path.exists():
            files[name] = {"sha256": sha256_file(path), "size_bytes": path.stat().st_size}
    manifest = {
        "stage": "prediction",
        "label_access": "no /metadata/D values read during prediction",
        "locked_rerun_name": "label-isolated locked rerun",
        "files": files,
    }
    write_json(manifest, run_dir / "prediction_manifest.json")
    return manifest


def _verify_prediction_manifest(run_dir: Path) -> dict[str, Any]:
    manifest_path = run_dir / "prediction_manifest.json"
    if not manifest_path.exists():
        return {"manifest_present": False, "verified": False, "reason": "prediction_manifest.json missing"}
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    mismatches = []
    for name, recorded in manifest.get("files", {}).items():
        path = run_dir / name
        if not path.exists():
            mismatches.append({"file": name, "reason": "missing"})
            continue
        current = sha256_file(path)
        if current != recorded.get("sha256"):
            mismatches.append({"file": name, "recorded": recorded.get("sha256"), "current": current})
    return {"manifest_present": True, "verified": not mismatches, "mismatches": mismatches}


def _write_segmentation_visual_diagnostics(run_dir: Path, trace: np.ndarray, config: dict, boundaries: np.ndarray, rough_positions: np.ndarray) -> None:
    rough = config["segmentation"].get("rough", {})
    smoothing_window = int(rough.get("smoothing_window", 1))
    polarity = rough.get("polarity", "absolute")
    if rough_positions.size:
        peak_signal = _peak_signal(trace, smoothing_window, polarity)
        plot_peak_overlay(
            trace,
            peak_signal,
            rough_positions,
            run_dir / "rough_peak_overlay.png",
            title="Rough segmentation selected peaks",
        )
    if config["segmentation"]["method"] != "paper_sliding":
        return
    fine = config["segmentation"].get("fine", {})
    window_size = int(fine.get("window_size", 1))
    left_range = int(fine.get("left_range", 1))
    right_range = int(fine.get("right_range", 1))
    details = []
    chosen_indices = np.linspace(0, max(0, rough_positions.size - 1), min(6, rough_positions.size)).astype(int)
    prefix = _prefix_sum(trace)
    for ordinal, rough_index in enumerate(chosen_indices):
        peak = int(rough_positions[int(rough_index)])
        midpoint, beta, alpha = refine_boundary(
            trace,
            peak,
            left_range=left_range,
            right_range=right_range,
            window_size=window_size,
            prefix=prefix,
        )
        lo = max(window_size, peak - left_range)
        hi = min(trace.size - window_size - 1, peak + right_range)
        positions = np.arange(lo, hi + 1, dtype=np.int64)
        gradients = _transition_scores_from_prefix(prefix, positions, window_size)
        plot_fine_boundary_window(
            trace,
            positions,
            gradients,
            peak=peak,
            alpha=alpha,
            beta=beta,
            boundary=midpoint,
            output=run_dir / f"fine_window_{ordinal:02d}_peak_{peak}.png",
        )
        details.append(
            {
                "sampled_boundary_index": int(rough_index),
                "rough_peak": peak,
                "beta_previous": int(beta),
                "alpha_current": int(alpha),
                "midpoint_boundary": int(midpoint),
            }
        )
    write_json(details, run_dir / "fine_window_diagnostics.json")


def run_fixed_block_control(
    config: dict,
    *,
    operation_count: int,
    row_length: int,
    seed: int = 0,
    sliding_run_dir: str | Path | None = None,
    posthoc_evaluate: bool = True,
) -> Path:
    """Deprecated fixed-reshape entry point.

    Fixed 1536x2122 reshaping is superseded because the local H5 stores
    for_paper as a native continuous column vector and provides no axis
    semantics proving one row is one operation.
    """
    raise RuntimeError(
        "fixed-block-control is disabled: 3259392 = 1536 x 2122 is only a "
        "divisibility fact, not axis-semantics evidence. Use the continuous "
        "paper_sliding pipeline and label-isolated locked rerun instead."
    )


def run_experiment(config: dict, *, seed: int | None = None, stop_after: str | None = None, notes: str = "") -> Path:
    """Run the unsupervised pipeline. This function never reads private-key data."""
    if stop_after is not None and stop_after not in STAGES:
        raise ValueError(f"Invalid stop stage: {stop_after}")
    seed = int(config["embedding"].get("random_state", 0) if seed is None else seed)
    random.seed(seed)
    np.random.seed(seed)
    project_root = Path(config["project"]["root"]).resolve()
    results_root = Path(config["project"]["results_dir"]).resolve()
    run_id = _run_id(config, seed)
    run_dir = results_root / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    logger = _logger(run_dir)
    start_time = time.perf_counter()
    status = "failed"
    metrics: dict[str, Any] = {}
    dump_config(config, run_dir / "config.yaml")
    write_json(environment_info(project_root), run_dir / "environment.json")
    try:
        logger.info("stage=load start")
        h5_audit = inspect_h5(config["data"]["h5_path"], include_values=False)
        h5_audit.update(
            prediction_stage=True,
            d_value_read=False,
            trace_dataset=config["data"]["trace_dataset"],
            processing_mode="continuous_trace",
            fixed_reshape=False,
            transpose=False,
        )
        write_json(h5_audit, run_dir / "h5_audit_prediction.json")
        trace = load_trace(config["data"]["h5_path"], config["data"]["trace_dataset"])
        logger.info("stage=load complete shape=%s", trace.shape)
        np.save(run_dir / "trace_shape.npy", np.asarray(trace.shape, dtype=np.int64))
        plot_trace(trace, run_dir / "trace_overview.png", title="Configured input trace")
        if stop_after == "load":
            status = "completed_partial"
            return run_dir

        logger.info("stage=preprocess start")
        processed = preprocess_trace(
            trace,
            smoothing_window=int(config["preprocess"].get("smoothing_window", 1)),
            center=bool(config["preprocess"].get("center", False)),
            scale=bool(config["preprocess"].get("scale", False)),
        )
        np.save(run_dir / "preprocessed.npy", processed)
        logger.info("stage=preprocess complete")
        if stop_after == "preprocess":
            status = "completed_partial"
            return run_dir

        logger.info("stage=segment start method=%s", config["segmentation"]["method"])
        trace_role = config.get("data", {}).get("trace_role", "original")
        segmentation = segment_from_config(processed, config["segmentation"])
        boundaries = segmentation.boundaries
        rough_positions = segmentation.rough_positions
        lengths = segmentation.lengths
        segmentation_diagnostics = dict(segmentation.diagnostics)
        segmentation_diagnostics.update(
            trace_role=trace_role,
            returned_count=int(lengths.size),
            detected_operation_count=int(lengths.size),
            reference_operation_count_read_during_prediction=False,
            detected_minus_reference=None,
            length_min=int(lengths.min()),
            length_max=int(lengths.max()),
            length_median=float(np.median(lengths)),
        )
        logger.info("stage=features start")
        alignment = config["segmentation"]["alignment"]
        matrix, feature_meta = extract_aligned_segments(
            processed,
            boundaries,
            method=alignment["method"],
            target=alignment["target"],
            max_target_length=alignment.get("max_target_length"),
        )
        np.save(run_dir / "boundaries.npy", boundaries)
        np.save(run_dir / "rough_positions.npy", rough_positions)
        _write_segment_table(run_dir, boundaries)
        _write_fine_details_table(run_dir, segmentation.fine_details)
        write_json(segmentation_diagnostics, run_dir / "segmentation_diagnostics.json")
        plot_segmentation(processed, boundaries, run_dir / "segmentation.png")
        plot_length_distribution(lengths, run_dir / "segment_lengths.png")
        _write_segmentation_visual_diagnostics(run_dir, processed, config, boundaries, rough_positions)
        logger.info("stage=segment complete segments=%d", lengths.size)
        if stop_after == "segment":
            status = "completed_partial"
            return run_dir

        logger.info("stage=features start")
        matrix, standardize_meta = standardize_segment_matrix(
            matrix,
            method=config.get("features", {}).get("standardize", "none"),
        )
        feature_meta.update(standardize_meta)
        np.save(run_dir / "segments.npy", matrix)
        write_json(feature_meta, run_dir / "feature_metadata.json")
        logger.info("stage=features complete shape=%s", matrix.shape)
        if stop_after == "features":
            status = "completed_partial"
            return run_dir

        logger.info("stage=embed start method=%s seed=%d", config["embedding"]["method"], seed)
        embedding, embedding_meta = embed_segments(matrix, config["embedding"], seed=seed)
        embedding_meta["input_matrix_shape"] = list(matrix.shape)
        embedding_meta["embedding_shape"] = list(embedding.shape)
        np.save(run_dir / "embedding.npy", embedding)
        write_json(embedding_meta, run_dir / "embedding_metadata.json")
        logger.info("stage=embed complete shape=%s", embedding.shape)
        if stop_after == "embed":
            status = "completed_partial"
            return run_dir

        logger.info("stage=cluster start method=%s", config["clustering"]["method"])
        cluster_labels, cluster_meta, tree = cluster_embedding(embedding, config["clustering"], seed=seed)
        predicted_operations = minority_operation_mapping(cluster_labels)
        np.save(run_dir / "cluster_labels.npy", cluster_labels)
        np.save(run_dir / "predicted_operations.npy", predicted_operations)
        if tree is not None:
            np.save(run_dir / "linkage.npy", tree)
        metrics = internal_metrics(embedding, cluster_labels)
        metrics["cluster_sizes"] = np.bincount(cluster_labels).tolist()
        write_json(cluster_meta, run_dir / "clustering_metadata.json")
        plot_embedding(embedding, cluster_labels, run_dir / "embedding_clusters.png", title="Unsupervised clusters")
        plot_dendrogram(tree, run_dir / "dendrogram.png")
        operation_outputs = _write_operation_outputs(
            run_dir,
            cluster_labels,
            expected_bits=int(config.get("recovery", {}).get("expected_key_bits", 1024)),
            prepend_msb_one=bool(config.get("recovery", {}).get("prepend_msb_one", False)),
            max_observed_per_bit=int(config.get("recovery", {}).get("max_observed_per_bit", 4)),
        )
        metrics["paper_mapping_robust_edit_distance"] = operation_outputs["minority"]["robust"]["edit_distance"]
        metrics["sm_mapping_policy"] = "larger cluster -> S; smaller cluster -> M"
        metrics["label_access"] = "prediction stage did not read /metadata/D values"
        write_json(metrics, run_dir / "metrics_internal.json")
        if matrix.shape[0] == cluster_labels.shape[0]:
            plot_segment_overlays(
                matrix,
                np.load(run_dir / "predicted_operations.npy"),
                run_dir / "segment_waveform_overlay_by_recovered_operation.png",
                title="Aligned segment overlays by recovered S/M label",
            )
        logger.info("stage=cluster complete metrics=%s", metrics)
        status = "completed"
        _write_prediction_manifest(run_dir)
        return run_dir
    except Exception:
        logger.exception("run failed")
        raise
    finally:
        duration = time.perf_counter() - start_time
        summary = {
            "experiment_id": run_id,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "config": config.get("_config_path", "generated override"),
            "seed": seed,
            "output_dir": str(run_dir),
            "metrics": json.dumps(metrics, ensure_ascii=False),
            "status": status,
            "duration_sec": round(duration, 6),
            "notes": notes,
        }
        write_json(summary, run_dir / "run_summary.json")
        _append_manifest(project_root, summary)


def load_saved_run_config(run_dir: str | Path) -> dict[str, Any]:
    """Load and validate the exact source-specific config frozen with a run."""
    run_path = Path(run_dir).resolve()
    config_path = run_path / "config.yaml"
    with config_path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError(f"Saved run config must be a mapping: {config_path}")
    config["_config_path"] = str(config_path)
    validate_config(config)
    return config


def _reference_operations_from_config(config: dict) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Build the post-hoc RSA reference labels from the evaluation config."""
    key = load_private_key_for_evaluation(
        config["data"]["h5_path"], config["data"]["private_key_dataset"], allow=True
    )
    trace_role = config.get("data", {}).get("trace_role", "unknown")
    role_key = "for_paper" if str(trace_role).startswith("for_paper") else str(trace_role)
    trace_reference = config.get("trace_reference", {}).get(role_key, {})
    drop = int(config["evaluation"].get("drop_leading_operations", trace_reference.get("leading_operations_removed", 0) or 0))
    truth = rsa_square_multiply_labels(key, drop_leading_operations=drop)
    true_bits = np.unpackbits(key, bitorder="big")
    expected_bits = int(config.get("recovery", {}).get("expected_key_bits", true_bits.size))
    reference_generation = config.get("reference_generation", {})
    bit_order_confirmed = bool(reference_generation.get("bit_order_confirmed", False))
    byte_order_confirmed = bool(reference_generation.get("byte_order_confirmed", False))
    scan_direction_confirmed = bool(reference_generation.get("exponent_scan_direction_confirmed", False))
    trace_count_confirmed = bool(trace_reference.get("reference_operation_count_confirmed", False))
    reference_semantics_confirmed = bool(
        config.get("evaluation", {}).get(
            "reference_semantics_confirmed",
            bit_order_confirmed and byte_order_confirmed and scan_direction_confirmed and trace_count_confirmed,
        )
    )
    reference_meta = {
        "reference_semantics": (
            "metadata/D unpacked with bitorder=big; every private-key bit emits S; "
            "bit=1 additionally emits M; bit/byte order and scan direction must be provenance-confirmed "
            "before position-wise metrics are formal"
        ),
        "reference_start_assumption": (
            f"trace_role={trace_role}; "
            f"drop_leading_operations={drop}; prepend_msb_one="
            f"{bool(config.get('recovery', {}).get('prepend_msb_one', False))}; "
            "no offset/shift search; prefix comparison starts at predicted operation index 0"
        ),
        "reference_semantics_confirmed": reference_semantics_confirmed,
        "trace_reference_count_confirmed": trace_count_confirmed,
        "reference_bit_order_confirmed": bit_order_confirmed and byte_order_confirmed and scan_direction_confirmed,
        "same_dataset_as_umaphc_paper": False,
        "method_transfer_experiment": True,
        "trace_reference": trace_reference,
        "reference_generation": reference_generation,
        "drop_leading_operations": drop,
        "expected_key_bits": expected_bits,
    }
    return truth, true_bits, reference_meta


def evaluate_run_from_saved_config(run_dir: str | Path) -> dict[str, Any]:
    """Evaluate a run using the same source-specific config used to create it."""
    return evaluate_run(load_saved_run_config(run_dir), run_dir)


def evaluate_run(config: dict, run_dir: str | Path) -> dict[str, Any]:
    """Explicit post-hoc label stage; cannot affect saved clusters or parameters."""
    run_path = Path(run_dir).resolve()
    manifest_check = _verify_prediction_manifest(run_path)
    predicted = np.load(run_path / "predicted_operations.npy")
    truth, true_bits, reference_meta = _reference_operations_from_config(config)
    external = evaluate_operations(
        predicted,
        truth,
        reference_semantics=reference_meta["reference_semantics"],
        reference_start_assumption=reference_meta["reference_start_assumption"],
        reference_semantics_confirmed=bool(reference_meta["reference_semantics_confirmed"]),
    )
    expected_bits = int(reference_meta["expected_key_bits"])
    prepend_msb_one = bool(config.get("recovery", {}).get("prepend_msb_one", False))
    max_observed_per_bit = int(config.get("recovery", {}).get("max_observed_per_bit", 4))
    strict = strict_square_multiply_decode(
        predicted, expected_bits=expected_bits, prepend_msb_one=prepend_msb_one
    )
    robust = robust_square_multiply_decode(
        predicted,
        expected_bits=expected_bits,
        prepend_msb_one=prepend_msb_one,
        max_observed_per_bit=max_observed_per_bit,
    )
    formal_reference_ready = bool(
        reference_meta["reference_semantics_confirmed"]
        and reference_meta["trace_reference_count_confirmed"]
        and reference_meta["reference_bit_order_confirmed"]
    )
    strict_key_eval_raw = compare_key_bits(strict.recovered_key_bits, true_bits)
    robust_key_eval_raw = compare_key_bits(robust.recovered_key_bits, true_bits)
    strict_key_eval = strict_key_eval_raw if formal_reference_ready else {key: None for key in strict_key_eval_raw}
    robust_key_eval = robust_key_eval_raw if formal_reference_ready else {key: None for key in robust_key_eval_raw}
    cluster_labels_path = run_path / "cluster_labels.npy"
    oracle = None
    if cluster_labels_path.exists():
        oracle_mapping = map_clusters_oracle(np.load(cluster_labels_path), truth)
        np.save(run_path / "operations_oracle_posthoc.npy", oracle_mapping.operations)
        oracle_external = evaluate_operations(
            oracle_mapping.operations,
            truth,
            reference_semantics=reference_meta["reference_semantics"],
            reference_start_assumption=reference_meta["reference_start_assumption"],
            reference_semantics_confirmed=bool(reference_meta["reference_semantics_confirmed"]),
        )
        oracle_strict = strict_square_multiply_decode(
            oracle_mapping.operations, expected_bits=expected_bits, prepend_msb_one=prepend_msb_one
        )
        oracle_robust = robust_square_multiply_decode(
            oracle_mapping.operations,
            expected_bits=expected_bits,
            prepend_msb_one=prepend_msb_one,
            max_observed_per_bit=max_observed_per_bit,
        )
        oracle = {
            "mapping": oracle_mapping.mapping,
            "score": oracle_mapping.score,
            "external": asdict(oracle_external),
            "strict": oracle_strict.to_dict(),
            "robust": oracle_robust.to_dict(),
            "strict_key_eval": compare_key_bits(oracle_strict.recovered_key_bits, true_bits),
            "robust_key_eval": compare_key_bits(oracle_robust.recovered_key_bits, true_bits),
            "reads_private_key": True,
        }
        plot_operation_sequence(
            oracle_mapping.operations,
            run_path / "operation_sequence_oracle_posthoc.png",
            title="Oracle post-hoc S/M operation sequence",
        )
    plot_key_bit_comparison(
        robust.recovered_key_bits,
        true_bits,
        run_path / "recovered_key_robust_bit_correctness.png",
        title="Robust recovered key bit correctness (post-hoc)",
    )
    embedding_path = run_path / "embedding.npy"
    if embedding_path.exists():
        embedding = np.load(embedding_path)
        compared = min(embedding.shape[0], truth.size)
        plot_embedding(
            embedding[:compared],
            truth[:compared],
            run_path / "embedding_posthoc_true_operations.png",
            title="Embedding colored by true operations (post-hoc only)",
        )
    result = asdict(external) | {
        "label_access_stage": "post-hoc explicit evaluation after prediction manifest verification",
        "prediction_manifest_check": manifest_check,
        "evaluation_config_path": str(Path(config.get("_config_path", run_path / "config.yaml")).resolve()),
        "trace_dataset": config["data"].get("trace_dataset"),
        "trace_role": config["data"].get("trace_role"),
        "same_dataset_as_umaphc_paper": reference_meta["same_dataset_as_umaphc_paper"],
        "method_transfer_experiment": reference_meta["method_transfer_experiment"],
        "trace_reference_count_confirmed": reference_meta["trace_reference_count_confirmed"],
        "trace_reference_count_match": bool(predicted.size == truth.size) if reference_meta["trace_reference_count_confirmed"] else None,
        "operation_index_alignment_confirmed": bool(external.index_alignment_valid),
        "reference_bit_order_confirmed": reference_meta["reference_bit_order_confirmed"],
        "reference_generation": reference_meta["reference_generation"],
        "trace_reference": reference_meta["trace_reference"],
        "strict_recovery": strict.to_dict(),
        "robust_recovery": robust.to_dict(),
        "strict_key_eval": strict_key_eval,
        "robust_key_eval": robust_key_eval,
        "strict_trace_bit_accuracy": None if not formal_reference_ready else strict_key_eval_raw["bit_accuracy_prefix_aligned"],
        "missing_leading_bits": None,
        "recovered_bit_count": robust_key_eval.get("recovered_key_length"),
        "true_bit_count": robust_key_eval.get("true_key_length"),
        "compared_bits": robust_key_eval.get("compared_bits"),
        "key_bit_accuracy_prefix": robust_key_eval.get("bit_accuracy_prefix_aligned"),
        "operation_grammar_valid": bool(strict.syntax_valid),
        "complete_key_exact": None if not formal_reference_ready else bool(robust_key_eval_raw["complete_key_exact"]),
        "oracle_posthoc": oracle,
    }
    write_json(strict.to_dict(), run_path / "recovered_key_grammar_strict_posthoc_labeled.json")
    write_json(robust.to_dict(), run_path / "recovered_key_grammar_robust_posthoc_labeled.json")
    write_json(result, run_path / "metrics_external.json")
    return result


def _json_if_exists(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _pearson_or_none(left: np.ndarray, right: np.ndarray) -> float | None:
    left = np.asarray(left, dtype=np.float64).reshape(-1)
    right = np.asarray(right, dtype=np.float64).reshape(-1)
    compared = min(left.size, right.size)
    if compared < 2:
        return None
    left = left[:compared]
    right = right[:compared]
    if float(left.std()) == 0.0 or float(right.std()) == 0.0:
        return None
    return float(np.corrcoef(left, right)[0, 1])


def _sequence_edit_counts(reference: np.ndarray, observed: np.ndarray) -> dict[str, int]:
    """Levenshtein edit distance from reference operations to observed operations."""
    ref = tuple(int(value) for value in np.asarray(reference, dtype=np.int8).reshape(-1))
    obs = tuple(int(value) for value in np.asarray(observed, dtype=np.int8).reshape(-1))
    dp: list[list[tuple[int, int, int, int]]] = [[(0, 0, 0, 0)] * (len(obs) + 1) for _ in range(len(ref) + 1)]
    for i in range(1, len(ref) + 1):
        prev = dp[i - 1][0]
        dp[i][0] = (prev[0] + 1, prev[1], prev[2] + 1, prev[3])
    for j in range(1, len(obs) + 1):
        prev = dp[0][j - 1]
        dp[0][j] = (prev[0] + 1, prev[1] + 1, prev[2], prev[3])
    for i, expected in enumerate(ref, start=1):
        for j, value in enumerate(obs, start=1):
            delete_prev = dp[i - 1][j]
            insert_prev = dp[i][j - 1]
            subst_prev = dp[i - 1][j - 1]
            substitution = int(value != expected)
            dp[i][j] = min(
                (delete_prev[0] + 1, delete_prev[1], delete_prev[2] + 1, delete_prev[3]),
                (insert_prev[0] + 1, insert_prev[1] + 1, insert_prev[2], insert_prev[3]),
                (subst_prev[0] + substitution, subst_prev[1], subst_prev[2], subst_prev[3] + substitution),
            )
    distance, insertions, deletions, substitutions = dp[-1][-1]
    return {
        "operation_edit_distance": int(distance),
        "operation_edit_insertions": int(insertions),
        "operation_edit_deletions": int(deletions),
        "operation_edit_substitutions": int(substitutions),
    }


def _first_failure_stage(diagnostic: dict[str, Any]) -> str:
    if not diagnostic.get("has_boundaries"):
        return "segmentation_missing"
    if not diagnostic.get("has_segments"):
        return "feature_alignment_missing"
    if not diagnostic.get("has_embedding"):
        return "umap_missing"
    if not diagnostic.get("has_cluster_labels"):
        return "hierarchical_clustering_missing"
    if diagnostic.get("count_delta") not in (None, 0):
        return "segmentation_count_mismatch_or_trace_semantics_mismatch"
    best = diagnostic.get("best_permutation_accuracy")
    nmi = diagnostic.get("nmi")
    if best is not None and nmi is not None and (float(best) < 0.75 or float(nmi) < 0.2):
        return "umap_hc_clusters_do_not_match_reference_operations"
    freq = diagnostic.get("frequency_mapping_accuracy")
    if best is not None and freq is not None and float(best) - float(freq) > 0.1:
        return "s_m_frequency_mapping_mismatch"
    strict = diagnostic.get("strict_bit_accuracy")
    if strict is not None and float(strict) < 0.99:
        return "rsa_strict_decode_failed_after_operation_classification"
    return "no_failure_identified_by_saved_artifacts"


def diagnose_existing_run(run_dir: str | Path) -> dict[str, Any]:
    """Phase-A diagnostic over saved arrays/JSON only; it does not refit UMAP."""
    run_path = Path(run_dir).resolve()
    config = load_saved_run_config(run_path)
    truth, true_bits, reference_meta = _reference_operations_from_config(config)
    diagnostic: dict[str, Any] = {
        "run_dir": str(run_path),
        "experiment_id": run_path.name,
        "trace_dataset": config["data"].get("trace_dataset"),
        "trace_role": config["data"].get("trace_role"),
        "reference_operation_count": int(truth.size),
        "reference_semantics": reference_meta["reference_semantics"],
        "reference_start_assumption": reference_meta["reference_start_assumption"],
        "reference_semantics_confirmed": bool(reference_meta["reference_semantics_confirmed"]),
        "segmentation_diagnostics": _json_if_exists(run_path / "segmentation_diagnostics.json"),
        "feature_metadata": _json_if_exists(run_path / "feature_metadata.json"),
        "embedding_metadata": _json_if_exists(run_path / "embedding_metadata.json"),
        "clustering_metadata": _json_if_exists(run_path / "clustering_metadata.json"),
        "metrics_internal": _json_if_exists(run_path / "metrics_internal.json"),
    }
    boundaries_path = run_path / "boundaries.npy"
    rough_path = run_path / "rough_positions.npy"
    segments_path = run_path / "segments.npy"
    embedding_path = run_path / "embedding.npy"
    labels_path = run_path / "cluster_labels.npy"
    predicted_path = run_path / "predicted_operations.npy"
    diagnostic.update(
        has_boundaries=boundaries_path.exists(),
        has_rough_positions=rough_path.exists(),
        has_segments=segments_path.exists(),
        has_embedding=embedding_path.exists(),
        has_cluster_labels=labels_path.exists(),
        has_predicted_operations=predicted_path.exists(),
    )
    lengths: np.ndarray | None = None
    if boundaries_path.exists():
        boundaries = np.load(boundaries_path)
        lengths = np.diff(boundaries)
        diagnostic.update(
            boundary_count=int(boundaries.size),
            segment_count=int(lengths.size),
            segment_length_min=int(lengths.min()),
            segment_length_median=float(np.median(lengths)),
            segment_length_max=int(lengths.max()),
            first_boundary=int(boundaries[0]),
            last_boundary=int(boundaries[-1]),
        )
    if rough_path.exists():
        rough_positions = np.load(rough_path)
        diagnostic["rough_peak_count"] = int(rough_positions.size)
        if rough_positions.size >= 2:
            intervals = np.diff(rough_positions)
            diagnostic.update(
                peak_interval_min=int(intervals.min()),
                peak_interval_median=float(np.median(intervals)),
                peak_interval_max=int(intervals.max()),
            )
    cluster_labels: np.ndarray | None = None
    if labels_path.exists():
        cluster_labels = np.load(labels_path)
        values, counts = np.unique(cluster_labels, return_counts=True)
        diagnostic["cluster_sizes"] = {str(int(value)): int(count) for value, count in zip(values, counts)}
        diagnostic["cluster_count"] = int(values.size)
        if lengths is not None and lengths.size == cluster_labels.size:
            diagnostic["segment_length_label_pearson"] = _pearson_or_none(lengths, cluster_labels)
            diagnostic["segment_length_by_cluster"] = {
                str(int(value)): {
                    "count": int((cluster_labels == value).sum()),
                    "mean": float(lengths[cluster_labels == value].mean()),
                    "median": float(np.median(lengths[cluster_labels == value])),
                }
                for value in values
            }
    if predicted_path.exists():
        predicted = np.load(predicted_path)
        external = evaluate_operations(
            predicted,
            truth,
            reference_semantics=reference_meta["reference_semantics"],
            reference_start_assumption=reference_meta["reference_start_assumption"],
            reference_semantics_confirmed=bool(reference_meta["reference_semantics_confirmed"]),
        )
        diagnostic.update(asdict(external))
        diagnostic.update(_sequence_edit_counts(truth, predicted))
        expected_bits = int(reference_meta["expected_key_bits"])
        prepend_msb_one = bool(config.get("recovery", {}).get("prepend_msb_one", False))
        max_observed_per_bit = int(config.get("recovery", {}).get("max_observed_per_bit", 4))
        strict = strict_square_multiply_decode(predicted, expected_bits=expected_bits, prepend_msb_one=prepend_msb_one)
        robust = robust_square_multiply_decode(
            predicted,
            expected_bits=expected_bits,
            prepend_msb_one=prepend_msb_one,
            max_observed_per_bit=max_observed_per_bit,
        )
        strict_key_eval = compare_key_bits(strict.recovered_key_bits, true_bits)
        robust_key_eval = compare_key_bits(robust.recovered_key_bits, true_bits)
        diagnostic.update(
            strict_recovered_key_length=strict.recovered_key_length,
            strict_bit_accuracy=strict_key_eval["bit_accuracy_prefix_aligned"],
            strict_complete_key_exact=strict_key_eval["complete_key_exact"],
            robust_recovered_key_length=robust.recovered_key_length,
            robust_bit_accuracy=robust_key_eval["bit_accuracy_prefix_aligned"],
            robust_complete_key_exact=robust_key_eval["complete_key_exact"],
            robust_edit_distance=robust.edit_distance,
            robust_insertions=robust.insertions,
            robust_deletions=robust.deletions,
            robust_substitutions=robust.substitutions,
        )
    embedding: np.ndarray | None = None
    if embedding_path.exists():
        embedding = np.load(embedding_path)
        diagnostic["embedding_shape"] = list(embedding.shape)
    if embedding is not None and cluster_labels is not None and embedding.shape[0] == cluster_labels.size:
        values = np.unique(cluster_labels)
        if values.size == 2:
            centroids = [embedding[cluster_labels == value].mean(axis=0) for value in values]
            radii = [
                float(np.linalg.norm(embedding[cluster_labels == value] - centroid, axis=1).mean())
                for value, centroid in zip(values, centroids)
            ]
            diagnostic["embedding_cluster_silhouette_saved_labels"] = float(
                silhouette_score(embedding, cluster_labels, metric="euclidean")
            )
            diagnostic["embedding_centroid_distance"] = float(np.linalg.norm(centroids[0] - centroids[1]))
            diagnostic["embedding_centroid_distance_over_mean_radius"] = float(
                diagnostic["embedding_centroid_distance"] / max(float(np.mean(radii)), 1e-12)
            )
    if segments_path.exists():
        segments = np.load(segments_path)
        diagnostic["segments_shape"] = list(segments.shape)
        if cluster_labels is not None and segments.shape[0] == cluster_labels.size and np.unique(cluster_labels).size == 2:
            medians = []
            for value in np.unique(cluster_labels):
                medians.append(np.median(segments[cluster_labels == value], axis=0))
            diagnostic["cluster_median_waveform_l2_distance"] = float(np.linalg.norm(medians[0] - medians[1]))
            diagnostic["cluster_median_waveform_mean_abs_distance"] = float(np.mean(np.abs(medians[0] - medians[1])))
    diagnostic["first_failure_stage"] = _first_failure_stage(diagnostic)
    return diagnostic


def diagnose_existing_runs(run_dirs: list[str | Path], *, config: dict | None = None) -> Path:
    """Write Phase-A diagnostics for one or more existing complete runs."""
    if config is None:
        config = load_saved_run_config(run_dirs[0])
    project_root = Path(config["project"]["root"]).resolve()
    diagnostic_root = project_root / "results" / "diagnostic_existing" / datetime.now().strftime("%Y%m%d-%H%M%S")
    diagnostic_root.mkdir(parents=True, exist_ok=False)
    rows = [diagnose_existing_run(run_dir) for run_dir in run_dirs]
    write_json(rows, diagnostic_root / "diagnostics_existing.json")
    flat_rows = []
    for row in rows:
        flat_rows.append(
            {
                key: (json.dumps(value, ensure_ascii=False) if isinstance(value, (dict, list)) else value)
                for key, value in row.items()
                if key
                in {
                    "run_dir",
                    "experiment_id",
                    "trace_role",
                    "trace_dataset",
                    "rough_peak_count",
                    "boundary_count",
                    "segment_count",
                    "segments_shape",
                    "embedding_shape",
                    "cluster_sizes",
                    "reference_operation_count",
                    "predicted_operation_count",
                    "count_delta",
                    "paper_comparable",
                    "index_alignment_valid",
                    "prefix_aligned_diagnostic_accuracy",
                    "frequency_mapping_accuracy",
                    "best_permutation_accuracy",
                    "nmi",
                    "ari",
                    "segment_length_label_pearson",
                    "embedding_centroid_distance_over_mean_radius",
                    "cluster_median_waveform_mean_abs_distance",
                    "strict_recovered_key_length",
                    "strict_bit_accuracy",
                    "strict_complete_key_exact",
                    "robust_edit_distance",
                    "robust_insertions",
                    "robust_deletions",
                    "robust_substitutions",
                    "first_failure_stage",
                }
            }
        )
    with (diagnostic_root / "diagnostics_existing.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        fieldnames = sorted({key for row in flat_rows for key in row})
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(flat_rows)
    return diagnostic_root


def run_oracle_diagnostics(config: dict, run_dirs: list[str | Path]) -> Path:
    """Label-using diagnostics only; results live outside the main metric namespace."""
    project_root = Path(config["project"]["root"]).resolve()
    diagnostic_root = project_root / "results" / "diagnostic" / datetime.now().strftime("%Y%m%d-%H%M%S")
    diagnostic_root.mkdir(parents=True, exist_ok=False)
    rows = []
    for run_dir in run_dirs:
        run_path = Path(run_dir).resolve()
        run_config = load_saved_run_config(run_path)
        truth, _, reference_meta = _reference_operations_from_config(run_config)
        row: dict[str, Any] = {
            "run_dir": str(run_path),
            "experiment_id": run_path.name,
            "trace_dataset": run_config["data"].get("trace_dataset"),
            "trace_role": run_config["data"].get("trace_role"),
            "reference_operation_count": int(truth.size),
            "reference_start_assumption": reference_meta["reference_start_assumption"],
        }
        if (run_path / "boundaries.npy").exists():
            lengths = np.diff(np.load(run_path / "boundaries.npy"))
            row.update(
                segments=int(lengths.size),
                length_min=int(lengths.min()),
                length_median=float(np.median(lengths)),
                length_max=int(lengths.max()),
                length_p99=float(np.percentile(lengths, 99)),
                segment_count_matches_truth=bool(lengths.size == truth.size),
            )
        if (run_path / "embedding.npy").exists():
            embedding = np.load(run_path / "embedding.npy")
            compared = min(embedding.shape[0], truth.size)
            labels = truth[:compared]
            if np.unique(labels).size == 2:
                model = LogisticRegression(max_iter=1000, random_state=0)
                cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
                scores = cross_val_score(model, embedding[:compared], labels, cv=cv, scoring="accuracy")
                row.update(
                    oracle_embedding_logreg_cv_mean=float(scores.mean()),
                    oracle_embedding_logreg_cv_std=float(scores.std()),
                )
                plot_embedding(
                    embedding[:compared],
                    labels,
                    diagnostic_root / f"{run_path.name}_embedding_true_labels.png",
                    title=f"Oracle diagnostic true labels: {run_path.name}",
                )
        rows.append(row)
    with (diagnostic_root / "oracle_diagnostics.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        fieldnames = sorted({key for row in rows for key in row})
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    write_json(rows, diagnostic_root / "oracle_diagnostics.json")
    return diagnostic_root
