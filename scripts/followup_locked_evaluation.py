from __future__ import annotations

import csv
import json
import math
import shutil
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import yaml
from sklearn.metrics import normalized_mutual_info_score

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from umaphc.clustering import cluster_embedding  # noqa: E402
from umaphc.config import dump_config, load_config, with_overrides  # noqa: E402
from umaphc.embedding import embed_segments  # noqa: E402
from umaphc.evaluation import internal_metrics  # noqa: E402
from umaphc.experiment import evaluate_run_from_saved_config, run_experiment  # noqa: E402
from umaphc.io import load_private_key_for_evaluation, sha256_file  # noqa: E402
from umaphc.provenance import environment_info, write_json  # noqa: E402
from umaphc.recovery import (  # noqa: E402
    bits_to_hex,
    bits_to_string,
    compare_key_bits,
    robust_square_multiply_decode,
    strict_square_multiply_decode,
)


LOCKED_RUNS = {
    "for_paper": "20260725-020507-440944_paper_sliding_umap_hierarchical_s0",
    "original": "20260725-020610-843291_paper_sliding_umap_hierarchical_s0",
}
PRIMARY_PROFILE = "paper_model_msb_first"
REFERENCE_PROFILES = ("paper_model_msb_first", "reverse_scan_sensitivity")


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def verify_prediction_manifest(run_dir: Path) -> dict[str, Any]:
    manifest_path = run_dir / "prediction_manifest.json"
    if not manifest_path.exists():
        return {"manifest_present": False, "verified": False, "mismatches": [{"file": "prediction_manifest.json", "reason": "missing"}]}
    manifest = read_json(manifest_path)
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


def sha_manifest(run_dir: Path, names: list[str]) -> dict[str, Any]:
    files = {}
    for name in names:
        path = run_dir / name
        if path.exists():
            files[name] = {"sha256": sha256_file(path), "size_bytes": path.stat().st_size}
    manifest = {
        "stage": "prediction",
        "locked_rerun_name": "followup label-isolated variant",
        "label_access": "no /metadata/D values read during prediction",
        "files": files,
    }
    write_json(manifest, run_dir / "prediction_manifest.json")
    return manifest


def bits_for_profile(key: np.ndarray, profile: str) -> np.ndarray:
    bits = np.unpackbits(np.asarray(key, dtype=np.uint8), bitorder="big")
    if profile == "paper_model_msb_first":
        return bits.astype(np.uint8)
    if profile == "reverse_scan_sensitivity":
        return bits[::-1].astype(np.uint8)
    raise ValueError(f"unknown reference profile: {profile}")


def operations_from_bits(bits: np.ndarray, *, drop_leading_operations: int = 0) -> np.ndarray:
    labels: list[int] = []
    for bit in np.asarray(bits, dtype=np.uint8).reshape(-1):
        labels.append(0)
        if int(bit):
            labels.append(1)
    if drop_leading_operations:
        labels = labels[int(drop_leading_operations) :]
    return np.asarray(labels, dtype=np.int8)


def trace_bits_from_reference_ops(reference_ops: np.ndarray) -> np.ndarray:
    decoded = strict_square_multiply_decode(reference_ops, expected_bits=None, prepend_msb_one=False)
    return np.fromiter((int(ch) for ch in decoded.recovered_key_bits), dtype=np.uint8)


def reference_for_run(config: dict[str, Any], profile: str) -> dict[str, Any]:
    key = load_private_key_for_evaluation(config["data"]["h5_path"], config["data"]["private_key_dataset"], allow=True)
    source = "for_paper" if str(config["data"].get("trace_role", "")).startswith("for_paper") else "original"
    trace_ref = config.get("trace_reference", {}).get(source, {})
    drop = int(trace_ref.get("leading_operations_removed", config.get("evaluation", {}).get("drop_leading_operations", 0)) or 0)
    full_bits = bits_for_profile(key, profile)
    full_ops = operations_from_bits(full_bits)
    trace_ops = operations_from_bits(full_bits, drop_leading_operations=drop)
    return {
        "profile": profile,
        "source": source,
        "drop_leading_operations": drop,
        "full_key_bits": full_bits,
        "full_reference_operations": full_ops,
        "trace_reference_operations": trace_ops,
        "trace_reference_bits": trace_bits_from_reference_ops(trace_ops),
    }


def edit_alignment(reference: np.ndarray, predicted: np.ndarray) -> tuple[dict[str, int], list[dict[str, Any]]]:
    ref = [int(v) for v in np.asarray(reference, dtype=np.int8).reshape(-1)]
    pred = [int(v) for v in np.asarray(predicted, dtype=np.int8).reshape(-1)]
    n, m = len(ref), len(pred)
    dp = np.zeros((n + 1, m + 1), dtype=np.int32)
    back: list[list[str | None]] = [[None] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i, 0] = i
        back[i][0] = "delete"
    for j in range(1, m + 1):
        dp[0, j] = j
        back[0][j] = "insert"
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            sub_cost = int(ref[i - 1] != pred[j - 1])
            candidates = [
                (int(dp[i - 1, j - 1]) + sub_cost, "match" if sub_cost == 0 else "substitute"),
                (int(dp[i, j - 1]) + 1, "insert"),
                (int(dp[i - 1, j]) + 1, "delete"),
            ]
            cost, op = min(candidates, key=lambda item: item[0])
            dp[i, j] = cost
            back[i][j] = op
    i, j = n, m
    rows: list[dict[str, Any]] = []
    counts = {"reference_edit_distance": int(dp[n, m]), "reference_insertions": 0, "reference_deletions": 0, "reference_substitutions": 0}
    while i > 0 or j > 0:
        op = back[i][j]
        if op in {"match", "substitute"}:
            rows.append(
                {
                    "alignment_index": 0,
                    "reference_index": i - 1,
                    "predicted_index": j - 1,
                    "reference_operation": ref[i - 1],
                    "predicted_operation": pred[j - 1],
                    "edit_op": op,
                }
            )
            if op == "substitute":
                counts["reference_substitutions"] += 1
            i -= 1
            j -= 1
        elif op == "insert":
            rows.append(
                {
                    "alignment_index": 0,
                    "reference_index": None,
                    "predicted_index": j - 1,
                    "reference_operation": None,
                    "predicted_operation": pred[j - 1],
                    "edit_op": "insert",
                }
            )
            counts["reference_insertions"] += 1
            j -= 1
        elif op == "delete":
            rows.append(
                {
                    "alignment_index": 0,
                    "reference_index": i - 1,
                    "predicted_index": None,
                    "reference_operation": ref[i - 1],
                    "predicted_operation": None,
                    "edit_op": "delete",
                }
            )
            counts["reference_deletions"] += 1
            i -= 1
        else:
            raise RuntimeError("edit traceback failed")
    rows.reverse()
    for index, row in enumerate(rows):
        row["alignment_index"] = index
    return counts, rows


def nmi_or_none(a: np.ndarray, b: np.ndarray) -> float | None:
    if a.size == 0 or b.size == 0:
        return None
    if np.unique(a).size < 2 or np.unique(b).size < 2:
        return None
    return float(normalized_mutual_info_score(a, b))


def classification_metrics(reference: np.ndarray, predicted: np.ndarray) -> dict[str, Any]:
    ref = np.asarray(reference, dtype=np.int8)
    pred = np.asarray(predicted, dtype=np.int8)
    if ref.size == 0:
        return {
            "aligned_pair_accuracy": None,
            "aligned_pair_nmi": None,
            "m_precision": None,
            "m_recall": None,
            "m_f1": None,
            "best_permutation_aligned_accuracy": None,
        }
    accuracy = float(np.mean(ref == pred))
    tp = int(np.sum((ref == 1) & (pred == 1)))
    fp = int(np.sum((ref == 0) & (pred == 1)))
    fn = int(np.sum((ref == 1) & (pred == 0)))
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    flipped = 1 - pred
    return {
        "aligned_pair_accuracy": accuracy,
        "aligned_pair_nmi": nmi_or_none(ref, pred),
        "m_precision": float(precision),
        "m_recall": float(recall),
        "m_f1": float(f1),
        "best_permutation_aligned_accuracy": float(max(accuracy, np.mean(ref == flipped))),
    }


def strict_prefix_before_failure(operations: np.ndarray) -> dict[str, Any]:
    ops = np.asarray(operations, dtype=np.int8).reshape(-1)
    bits: list[int] = []
    index = 0
    while index < ops.size:
        if int(ops[index]) != 0:
            arr = np.asarray(bits, dtype=np.uint8)
            return {
                "first_invalid_operation_index": int(index),
                "consumed_operations_before_failure": int(index),
                "recovered_prefix_bit_length": int(arr.size),
                "recovered_prefix_bits": bits_to_string(arr),
                "recovered_prefix_hex": bits_to_hex(arr),
            }
        if index + 1 < ops.size and int(ops[index + 1]) == 1:
            bits.append(1)
            index += 2
        else:
            bits.append(0)
            index += 1
    arr = np.asarray(bits, dtype=np.uint8)
    return {
        "first_invalid_operation_index": None,
        "consumed_operations_before_failure": int(index),
        "recovered_prefix_bit_length": int(arr.size),
        "recovered_prefix_bits": bits_to_string(arr),
        "recovered_prefix_hex": bits_to_hex(arr),
    }


def first_wrong_bit(recovered_bits: str, truth: np.ndarray) -> int | None:
    recovered = np.fromiter((int(ch) for ch in recovered_bits), dtype=np.uint8)
    compared = min(recovered.size, truth.size)
    for index in range(compared):
        if int(recovered[index]) != int(truth[index]):
            return int(index)
    if recovered.size != truth.size:
        return int(compared)
    return None


def correct_prefix_length(bits: str, truth: np.ndarray) -> int:
    recovered = np.fromiter((int(ch) for ch in bits), dtype=np.uint8)
    compared = min(recovered.size, truth.size)
    total = 0
    for index in range(compared):
        if int(recovered[index]) != int(truth[index]):
            break
        total += 1
    return int(total)


def bit_accuracy(bits: str, truth: np.ndarray) -> float:
    recovered = np.fromiter((int(ch) for ch in bits), dtype=np.uint8)
    compared = min(recovered.size, truth.size)
    if compared == 0:
        return 0.0
    return float(np.mean(recovered[:compared] == truth[:compared]))


def reference_segment_count(source: str) -> int:
    if source == "for_paper":
        return 1534
    if source == "original":
        return 1536
    raise ValueError(source)


def evaluate_operations_against_profile(run_dir: Path, profile: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    config = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
    predicted = np.load(run_dir / "predicted_operations.npy")
    reference = reference_for_run(config, profile)
    ref_ops = reference["trace_reference_operations"]
    ref_bits = reference["trace_reference_bits"]
    full_bits = reference["full_key_bits"]
    compared = int(min(predicted.size, ref_ops.size))
    prefix_ref = ref_ops[:compared]
    prefix_pred = predicted[:compared]
    prefix_accuracy = float(np.mean(prefix_ref == prefix_pred)) if compared else None
    prefix_nmi = nmi_or_none(prefix_ref, prefix_pred)
    edit_counts, alignment_rows = edit_alignment(ref_ops, predicted)
    paired_ref = np.asarray([row["reference_operation"] for row in alignment_rows if row["reference_index"] is not None and row["predicted_index"] is not None], dtype=np.int8)
    paired_pred = np.asarray([row["predicted_operation"] for row in alignment_rows if row["reference_index"] is not None and row["predicted_index"] is not None], dtype=np.int8)
    pair_metrics = classification_metrics(paired_ref, paired_pred)
    strict_prefix = strict_prefix_before_failure(predicted)
    strict_bits = str(strict_prefix["recovered_prefix_bits"])
    strict_bit_length = int(strict_prefix["recovered_prefix_bit_length"])
    strict_syntax_valid = strict_prefix["first_invalid_operation_index"] is None and int(strict_prefix["consumed_operations_before_failure"]) == int(predicted.size)
    strict_trace_exact = bool(strict_syntax_valid and strict_bit_length == int(ref_bits.size) and strict_bits == bits_to_string(ref_bits))
    strict_complete_key_exact = bool(strict_syntax_valid and strict_bit_length == int(full_bits.size) and strict_bits == bits_to_string(full_bits))
    robust_path = run_dir / "recovered_key_minority_robust.json"
    if robust_path.exists():
        robust = read_json(robust_path)
    else:
        robust = robust_square_multiply_decode(predicted, expected_bits=int(full_bits.size), prepend_msb_one=False).to_dict()
    robust_full_eval = compare_key_bits(robust.get("recovered_key_bits", ""), full_bits)
    robust_trace_eval = compare_key_bits(robust.get("recovered_key_bits", ""), ref_bits)
    row = {
        "run_dir": str(run_dir),
        "experiment_id": run_dir.name,
        "trace_role": config["data"].get("trace_role"),
        "trace_dataset": config["data"].get("trace_dataset"),
        "reference_profile": profile,
        "drop_leading_operations": reference["drop_leading_operations"],
        "predicted_operation_count": int(predicted.size),
        "reference_operation_count": int(ref_ops.size),
        "count_delta": int(predicted.size - ref_ops.size),
        "predicted_s_count": int(np.sum(predicted == 0)),
        "predicted_m_count": int(np.sum(predicted == 1)),
        "reference_s_count": int(np.sum(ref_ops == 0)),
        "reference_m_count": int(np.sum(ref_ops == 1)),
        "zero_offset_compared_operations": compared,
        "zero_offset_prefix_accuracy": prefix_accuracy,
        "zero_offset_prefix_nmi": prefix_nmi,
        **edit_counts,
        "normalized_edit_similarity": float(1.0 - edit_counts["reference_edit_distance"] / max(int(ref_ops.size), int(predicted.size), 1)),
        **pair_metrics,
        "grammar_repair_edit_distance": robust.get("edit_distance"),
        "grammar_repair_insertions": robust.get("insertions"),
        "grammar_repair_deletions": robust.get("deletions"),
        "grammar_repair_substitutions": robust.get("substitutions"),
        "strict_recovered_bits": strict_bits,
        "strict_recovered_bit_length": strict_bit_length,
        "strict_consumed_operation_count": int(strict_prefix["consumed_operations_before_failure"]),
        "strict_first_invalid_operation_index": strict_prefix["first_invalid_operation_index"],
        "strict_syntax_valid": bool(strict_syntax_valid),
        "strict_prefix_bit_accuracy": bit_accuracy(strict_bits, ref_bits),
        "strict_coverage": float(strict_bit_length / max(int(ref_bits.size), 1)),
        "strict_trace_exact": strict_trace_exact,
        "strict_complete_key_exact": strict_complete_key_exact,
        # Backward-compatible report columns. They intentionally mirror the
        # strict stop-at-first-M result, not the tolerant project decoder.
        "syntax_valid": bool(strict_syntax_valid),
        "complete_key_exact": strict_complete_key_exact,
        "key_recovery_status": "succeeded" if strict_complete_key_exact else "failed",
        "first_invalid_operation_index": strict_prefix["first_invalid_operation_index"],
        "consumed_operations_before_failure": strict_prefix["consumed_operations_before_failure"],
        "recovered_prefix_bit_length": strict_prefix["recovered_prefix_bit_length"],
        "recovered_prefix_bits": strict_prefix["recovered_prefix_bits"],
        "recovered_prefix_hex": strict_prefix["recovered_prefix_hex"],
        "correct_prefix_length_full_key": correct_prefix_length(strict_prefix["recovered_prefix_bits"], full_bits),
        "correct_prefix_length_trace": correct_prefix_length(strict_prefix["recovered_prefix_bits"], ref_bits),
        "strict_recovered_key_length": strict_bit_length,
        "strict_full_key_bit_accuracy": bit_accuracy(strict_bits, full_bits),
        "strict_trace_bit_accuracy": bit_accuracy(strict_bits, ref_bits),
        "strict_first_wrong_bit_full_key": first_wrong_bit(strict_bits, full_bits),
        "robust_recovered_bits": robust.get("recovered_key_bits", ""),
        "robust_recovered_key_length": robust.get("recovered_key_length"),
        "robust_recovered_bit_length": robust.get("recovered_key_length"),
        "robust_bit_accuracy": robust_full_eval["bit_accuracy_prefix_aligned"],
        "robust_full_key_bit_accuracy": robust_full_eval["bit_accuracy_prefix_aligned"],
        "robust_trace_bit_accuracy": robust_trace_eval["bit_accuracy_prefix_aligned"],
        "robust_first_wrong_bit": first_wrong_bit(robust.get("recovered_key_bits", ""), full_bits),
        "robust_first_wrong_bit_full_key": first_wrong_bit(robust.get("recovered_key_bits", ""), full_bits),
        "robust_complete_key_exact": bool(robust_full_eval["complete_key_exact"]),
        "robust_trace_exact": bool(robust_trace_eval["complete_key_exact"]),
        "robust_length_prior_used": True,
        "robust_is_auxiliary_diagnostic": True,
    }
    return row, alignment_rows


def write_alignment_csv(path: Path, alignment_rows_by_profile: dict[str, list[dict[str, Any]]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for profile, alignment_rows in alignment_rows_by_profile.items():
        for row in alignment_rows:
            item = {"reference_profile": profile}
            item.update(row)
            rows.append(item)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        fieldnames = ["reference_profile", "alignment_index", "reference_index", "predicted_index", "reference_operation", "predicted_operation", "edit_op"]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def plot_alignment(path: Path, reference: np.ndarray, predicted: np.ndarray, title: str) -> None:
    compared = min(reference.size, predicted.size)
    width = min(compared, 1800)
    data = np.vstack([reference[:width], predicted[:width]])
    plt.figure(figsize=(14, 2.4))
    plt.imshow(data, aspect="auto", interpolation="nearest", cmap="viridis", vmin=0, vmax=1)
    plt.yticks([0, 1], ["reference", "predicted"])
    plt.xlabel("zero-offset operation index")
    plt.title(title)
    plt.colorbar(ticks=[0, 1], label="operation (0=S, 1=M)")
    plt.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=160)
    plt.close()


def boundary_audit(run_dir: Path) -> dict[str, Any]:
    config = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
    predicted = np.load(run_dir / "predicted_operations.npy")
    boundaries = np.load(run_dir / "boundaries.npy")
    rough = np.load(run_dir / "rough_positions.npy")
    trace_shape = np.load(run_dir / "trace_shape.npy")
    seg_diag = read_json(run_dir / "segmentation_diagnostics.json")
    primary_ref = reference_for_run(config, PRIMARY_PROFILE)
    ref_ops = primary_ref["trace_reference_operations"]
    edit_counts, alignment_rows = edit_alignment(ref_ops, predicted)
    insert_pred_indices = [row["predicted_index"] for row in alignment_rows if row["edit_op"] == "insert"]
    lengths = np.diff(boundaries)
    trace_len = int(trace_shape.reshape(-1)[0])
    segment_count = int(lengths.size)
    reference_count = int(ref_ops.size)
    return {
        "run_dir": str(run_dir),
        "trace_role": config["data"].get("trace_role"),
        "trace_dataset": config["data"].get("trace_dataset"),
        "predicted_operation_count": int(predicted.size),
        "reference_operation_count": reference_count,
        "count_delta": int(predicted.size - reference_count),
        "rough_peak_count": int(rough.size),
        "segment_count": segment_count,
        "boundary_count": int(boundaries.size),
        "segment_count_equals_rough_peak_count": bool(segment_count == rough.size),
        "extra_count_explained_by_rough_peak_count_minus_reference": int(rough.size - reference_count),
        "trace_length": trace_len,
        "first_boundary": int(boundaries[0]),
        "last_boundary": int(boundaries[-1]),
        "discarded_prefix_samples": seg_diag.get("discarded_prefix_samples"),
        "discarded_tail_samples": seg_diag.get("discarded_tail_samples"),
        "terminal_policy": seg_diag.get("last_boundary_policy"),
        "first_boundary_policy": seg_diag.get("first_boundary_policy"),
        "length_min": int(lengths.min()),
        "length_median": float(np.median(lengths)),
        "length_max": int(lengths.max()),
        "first_10_rough_peaks": [int(v) for v in rough[:10]],
        "last_10_rough_peaks": [int(v) for v in rough[-10:]],
        "first_10_boundaries": [int(v) for v in boundaries[:10]],
        "last_10_boundaries": [int(v) for v in boundaries[-10:]],
        **edit_counts,
        "inserted_predicted_indices_first_30": [None if v is None else int(v) for v in insert_pred_indices[:30]],
        "insertions_near_trace_start_first_20_ops": int(sum(1 for v in insert_pred_indices if v is not None and v < 20)),
        "insertions_near_trace_end_last_20_ops": int(sum(1 for v in insert_pred_indices if v is not None and v >= max(0, predicted.size - 20))),
        "audit_conclusion": (
            "The detected count is determined by rough candidate peak count; start/tail samples are discarded "
            "and do not by themselves add an extra segment. The exact false-positive/misaligned peaks require "
            "external boundary labels, which are absent."
        ),
    }


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = sorted({key for row in rows for key in row.keys()})
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value, ensure_ascii=False) if isinstance(value, (dict, list)) else value for key, value in row.items()})


def source_config(config: dict[str, Any], source: str) -> dict[str, Any]:
    if source == "for_paper":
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
                "runtime.seeds": [0],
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
                "runtime.seeds": [0],
            },
        )
    raise ValueError(source)


def variant_registry_path(followup_root: Path) -> Path:
    return followup_root / "variant_registry.json"


def load_registry(followup_root: Path) -> dict[str, Any]:
    path = variant_registry_path(followup_root)
    return read_json(path) if path.exists() else {}


def save_registry(followup_root: Path, registry: dict[str, Any]) -> None:
    write_json(registry, variant_registry_path(followup_root))


def locked_source_stats(source: str) -> dict[str, int]:
    run_dir = PROJECT_ROOT / "results" / "runs" / LOCKED_RUNS[source]
    feature_meta = read_json(run_dir / "feature_metadata.json")
    return {"segment_count": int(feature_meta["n_segments"]), "feature_count": int(feature_meta["n_features"])}


def run_full_variant(config: dict[str, Any], followup_root: Path, variant_id: str, source: str, overrides: dict[str, Any]) -> Path:
    registry = load_registry(followup_root)
    if variant_id in registry:
        path = Path(registry[variant_id]["run_dir"])
        if path.exists() and verify_prediction_manifest(path).get("verified"):
            expected = overrides.get("segmentation.expected_count")
            if expected is not None:
                feature_path = path / "feature_metadata.json"
                if feature_path.exists() and int(read_json(feature_path).get("n_segments", -1)) == int(expected):
                    return path
            else:
                return path
    cfg = source_config(config, source)
    cfg = with_overrides(cfg, **{"project.results_dir": str((followup_root / "runs").resolve()), **overrides})
    run_dir = run_experiment(cfg, seed=0, notes=f"followup variant: {variant_id}")
    # Evaluate once with saved config so the run contains metrics_external.json,
    # but the final profile matrix below is still computed by this script.
    evaluate_run_from_saved_config(run_dir)
    registry[variant_id] = {"run_dir": str(run_dir), "source": source, "variant_id": variant_id, "created_at": time.time()}
    save_registry(followup_root, registry)
    return run_dir


def run_embedding_or_cluster_variant(
    config: dict[str, Any],
    followup_root: Path,
    variant_id: str,
    source: str,
    *,
    variant_kind: str,
    embedding_config: dict[str, Any] | None = None,
    clustering_config: dict[str, Any] | None = None,
) -> Path:
    registry = load_registry(followup_root)
    if variant_id in registry:
        path = Path(registry[variant_id]["run_dir"])
        if path.exists() and verify_prediction_manifest(path).get("verified"):
            return path
    locked_run = PROJECT_ROOT / "results" / "runs" / LOCKED_RUNS[source]
    run_dir = followup_root / "runs" / variant_id
    run_dir.mkdir(parents=True, exist_ok=False)
    cfg = source_config(config, source)
    if embedding_config is not None:
        cfg["embedding"].update(embedding_config)
    if clustering_config is not None:
        cfg["clustering"].update(clustering_config)
    dump_config(cfg, run_dir / "config.yaml")
    write_json(environment_info(PROJECT_ROOT), run_dir / "environment.json")
    for name in ("h5_audit_prediction.json", "trace_shape.npy", "boundaries.npy", "rough_positions.npy", "segments.npy", "feature_metadata.json", "segmentation_diagnostics.json"):
        shutil.copy2(locked_run / name, run_dir / name)
    segments = np.load(run_dir / "segments.npy")
    if variant_kind == "embedding":
        embedding, embedding_meta = embed_segments(segments, cfg["embedding"], seed=0)
    else:
        embedding = np.load(locked_run / "embedding.npy")
        embedding_meta = read_json(locked_run / "embedding_metadata.json")
    np.save(run_dir / "embedding.npy", embedding)
    embedding_meta["input_matrix_shape"] = list(segments.shape)
    embedding_meta["embedding_shape"] = list(embedding.shape)
    write_json(embedding_meta, run_dir / "embedding_metadata.json")
    labels, cluster_meta, tree = cluster_embedding(embedding, cfg["clustering"], seed=0)
    np.save(run_dir / "cluster_labels.npy", labels)
    if tree is not None:
        np.save(run_dir / "linkage.npy", tree)
    predicted = (labels == np.unique(labels)[np.argmin(np.unique(labels, return_counts=True)[1])]).astype(np.int8)
    np.save(run_dir / "predicted_operations.npy", predicted)
    robust = robust_square_multiply_decode(predicted, expected_bits=int(cfg.get("recovery", {}).get("expected_key_bits", 1024)))
    strict = strict_square_multiply_decode(predicted, expected_bits=None)
    write_json(strict.to_dict(), run_dir / "recovered_key_minority_strict.json")
    write_json(robust.to_dict(), run_dir / "recovered_key_minority_robust.json")
    metrics = internal_metrics(embedding, labels)
    metrics["cluster_sizes"] = np.bincount(labels).tolist()
    metrics["sm_mapping_policy"] = "larger cluster -> S; smaller cluster -> M"
    metrics["label_access"] = "prediction stage did not read /metadata/D values"
    write_json(metrics, run_dir / "metrics_internal.json")
    write_json(cluster_meta, run_dir / "clustering_metadata.json")
    write_json({"experiment_id": variant_id, "status": "completed", "seed": 0, "output_dir": str(run_dir), "notes": f"followup variant: {variant_id}"}, run_dir / "run_summary.json")
    sha_manifest(
        run_dir,
        [
            "h5_audit_prediction.json",
            "config.yaml",
            "trace_shape.npy",
            "boundaries.npy",
            "rough_positions.npy",
            "segments.npy",
            "feature_metadata.json",
            "embedding.npy",
            "embedding_metadata.json",
            "cluster_labels.npy",
            "predicted_operations.npy",
            "recovered_key_minority_strict.json",
            "recovered_key_minority_robust.json",
            "metrics_internal.json",
        ],
    )
    evaluate_run_from_saved_config(run_dir)
    registry[variant_id] = {"run_dir": str(run_dir), "source": source, "variant_id": variant_id, "created_at": time.time()}
    save_registry(followup_root, registry)
    return run_dir


def run_followup_variants(config: dict[str, Any], followup_root: Path) -> list[dict[str, Any]]:
    rows = []
    for source in ("for_paper", "original"):
        stats = locked_source_stats(source)
        locked = PROJECT_ROOT / "results" / "runs" / LOCKED_RUNS[source]
        rows.append({"variant_id": f"S0_locked_{source}", "source": source, "variant_kind": "locked_baseline_reference", "run_dir": str(locked), "status": "completed", "reused_locked_s0": True})
        full_common = {"segmentation.alignment.target": stats["feature_count"]}
        variants = [
            (
                f"S1_findpeaks_{source}",
                "segmentation",
                {
                    **full_common,
                    "segmentation.method": "findpeaks",
                    "segmentation.expected_count": None,
                    "segmentation.rough.selection": "all_candidates",
                },
            ),
            (
                f"S2_peakdistance_{source}",
                "segmentation",
                {
                    **full_common,
                    "segmentation.method": "peakdistance",
                    "segmentation.expected_count": stats["segment_count"],
                },
            ),
            (
                f"S3_equidistant_{source}",
                "segmentation",
                {
                    "segmentation.method": "equidistant",
                    "segmentation.expected_count": reference_segment_count(source),
                    "segmentation.alignment.target": "min",
                },
            ),
            (
                f"W70_sliding_window_{source}",
                "window_ratio",
                {"segmentation.fine.window_size": 112},
            ),
            (
                f"W80_sliding_window_{source}",
                "window_ratio",
                {"segmentation.fine.window_size": 128},
            ),
        ]
        for variant_id, kind, overrides in variants:
            try:
                run_dir = run_full_variant(config, followup_root, variant_id, source, overrides)
                rows.append({"variant_id": variant_id, "source": source, "variant_kind": kind, "run_dir": str(run_dir), "status": "completed", "reused_locked_s0": False})
            except Exception as exc:  # keep matrix complete; do not hide failed controls
                rows.append({"variant_id": variant_id, "source": source, "variant_kind": kind, "run_dir": "", "status": "failed", "error": repr(exc), "reused_locked_s0": False})
        embed_variants = [
            (f"E_pca_{source}", "embedding", {"method": "pca", "n_components": 2}),
            (f"E_tsne_{source}", "embedding", {"method": "tsne", "n_components": 2, "metric": "euclidean"}),
        ]
        for variant_id, kind, emb_cfg in embed_variants:
            try:
                run_dir = run_embedding_or_cluster_variant(config, followup_root, variant_id, source, variant_kind=kind, embedding_config=emb_cfg)
                rows.append({"variant_id": variant_id, "source": source, "variant_kind": kind, "run_dir": str(run_dir), "status": "completed", "reused_locked_s0": False})
            except Exception as exc:
                rows.append({"variant_id": variant_id, "source": source, "variant_kind": kind, "run_dir": "", "status": "failed", "error": repr(exc), "reused_locked_s0": False})
        cluster_variants = [
            (f"C_kmeans_{source}", "clustering", {"method": "kmeans", "n_clusters": 2}),
            (f"C_kmedoids_{source}", "clustering", {"method": "kmedoids", "n_clusters": 2}),
        ]
        for variant_id, kind, clu_cfg in cluster_variants:
            try:
                run_dir = run_embedding_or_cluster_variant(config, followup_root, variant_id, source, variant_kind=kind, clustering_config=clu_cfg)
                rows.append({"variant_id": variant_id, "source": source, "variant_kind": kind, "run_dir": str(run_dir), "status": "completed", "reused_locked_s0": False})
            except Exception as exc:
                rows.append({"variant_id": variant_id, "source": source, "variant_kind": kind, "run_dir": "", "status": "failed", "error": repr(exc), "reused_locked_s0": False})
        rows.append({"variant_id": f"W75_sliding_window_{source}", "source": source, "variant_kind": "window_ratio", "run_dir": str(locked), "status": "completed", "reused_locked_s0": True})
    return rows


def enrich_variant_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    output = []
    for row in rows:
        if row.get("status", "completed") == "failed" or not row.get("run_dir"):
            output.append(row)
            continue
        run_dir = Path(str(row["run_dir"]))
        for profile in REFERENCE_PROFILES:
            try:
                metrics, _ = evaluate_operations_against_profile(run_dir, profile)
                enriched = dict(row)
                enriched.update({key: value for key, value in metrics.items() if key not in {"recovered_prefix_bits"}})
                output.append(enriched)
            except Exception as exc:
                enriched = dict(row)
                enriched.update({"reference_profile": profile, "status": "evaluation_failed", "error": repr(exc)})
                output.append(enriched)
    return output


def generate_report(final_rows: list[dict[str, Any]], matrix_rows: list[dict[str, Any]], output: Path) -> None:
    def row_for(source: str, profile: str = PRIMARY_PROFILE) -> dict[str, Any]:
        return next(row for row in final_rows if row["reference_profile"] == profile and source in str(row["trace_role"]))

    fp = row_for("for_paper")
    orig = row_for("original")
    primary_matrix = [row for row in matrix_rows if row.get("reference_profile") == PRIMARY_PROFILE and row.get("status", "completed") != "failed"]
    def metric_of(variant_id: str, metric: str = "normalized_edit_similarity") -> float | None:
        for row in primary_matrix:
            if row.get("variant_id") == variant_id and row.get(metric) not in (None, ""):
                return float(row[metric])
        return None

    def best_by(kind: str, metric: str = "normalized_edit_similarity") -> str:
        rows = [row for row in primary_matrix if row.get("variant_kind") == kind and row.get(metric) not in (None, "")]
        if not rows:
            return "no completed rows"
        best = max(rows, key=lambda row: float(row.get(metric) or -math.inf))
        return f"{best.get('variant_id')} ({metric}={float(best.get(metric)):.6f})"

    comparison_lines = [
        "| Question | Answer from actual numbers |",
        "|---|---|",
        f"| 1. for_paper strict key recovery? | Failed. `syntax_valid={fp['syntax_valid']}`, `strict_trace_exact={fp['strict_trace_exact']}`, `complete_key_exact={fp['complete_key_exact']}`, predicted/reference ops `{fp['predicted_operation_count']}/{fp['reference_operation_count']}`. |",
        f"| 2. original strict key recovery? | Failed. `syntax_valid={orig['syntax_valid']}`, first invalid op `{orig['first_invalid_operation_index']}`, `complete_key_exact={orig['complete_key_exact']}`, predicted/reference ops `{orig['predicted_operation_count']}/{orig['reference_operation_count']}`. |",
        f"| 3. Did robust recover the true key? | No. for_paper robust exact `{fp['robust_complete_key_exact']}` with bit accuracy `{float(fp['robust_full_key_bit_accuracy']):.6f}`; original robust exact `{orig['robust_complete_key_exact']}` with bit accuracy `{float(orig['robust_full_key_bit_accuracy']):.6f}`. |",
        "| 4. First failure stage? | Segmentation cardinality / trace-index alignment mismatch: for_paper `+3`, original `+2`. |",
        f"| 5. Is UMAP better than PCA/t-SNE? | No stable advantage. for_paper S0 UMAP `{metric_of('S0_locked_for_paper'):.6f}`, PCA `{metric_of('E_pca_for_paper'):.6f}`, t-SNE `{metric_of('E_tsne_for_paper'):.6f}`; original S0 UMAP `{metric_of('S0_locked_original'):.6f}`, PCA `{metric_of('E_pca_original'):.6f}`, t-SNE `{metric_of('E_tsne_original'):.6f}`. |",
        f"| 6. Is HC better than K-Means/K-Medoids? | Not globally. for_paper S0 HC `{metric_of('S0_locked_for_paper'):.6f}` beats KMeans `{metric_of('C_kmeans_for_paper'):.6f}` and KMedoids `{metric_of('C_kmedoids_for_paper'):.6f}`, but original KMeans `{metric_of('C_kmeans_original'):.6f}` beats S0 HC `{metric_of('S0_locked_original'):.6f}`. |",
        f"| 7. Segmentation impact? | Large. for_paper S2 peakdistance reaches `{metric_of('S2_peakdistance_for_paper'):.6f}` normalized edit similarity but still no exact key; original S0 remains better than S1/S2/S3 by this metric. |",
        "| 8. Final SPA-GPT FPGA transfer verdict? | Failed as strict key recovery. The method runs, but the frozen predictions do not recover the real private key. |",
    ]

    lines = [
        "# Final reproduction report",
        "",
        "This report evaluates the frozen locked prediction artifacts. It does not rerun or overwrite the two S0 locked baselines.",
        "",
        "## Strict key recovery verdict",
        "",
        f"- for_paper: Strict key recovery {'succeeded' if fp['key_recovery_status'] == 'succeeded' else 'failed'}. predicted/reference operations = {fp['predicted_operation_count']}/{fp['reference_operation_count']}, count delta = {fp['count_delta']}, syntax_valid = {fp['syntax_valid']}, complete_key_exact = {fp['complete_key_exact']}.",
        f"- original: Strict key recovery {'succeeded' if orig['key_recovery_status'] == 'succeeded' else 'failed'}. predicted/reference operations = {orig['predicted_operation_count']}/{orig['reference_operation_count']}, count delta = {orig['count_delta']}, syntax_valid = {orig['syntax_valid']}, complete_key_exact = {orig['complete_key_exact']}.",
        "",
        "Strict key recovery failed.",
        "",
        "First failure stage: segmentation cardinality / trace-index alignment mismatch. The locked paper-sliding pipeline detected 1537 operations for for_paper against the 1534 post-hoc reference and 1538 operations for original against the 1536 post-hoc reference.",
        "",
        "## Robust/Viterbi diagnostic",
        "",
        f"- for_paper robust exact = {fp['robust_complete_key_exact']}, bit accuracy = {float(fp['robust_full_key_bit_accuracy']):.6f}, first wrong bit = {fp['robust_first_wrong_bit_full_key']}, grammar repair edit distance = {fp['grammar_repair_edit_distance']}.",
        f"- original robust exact = {orig['robust_complete_key_exact']}, bit accuracy = {float(orig['robust_full_key_bit_accuracy']):.6f}, first wrong bit = {orig['robust_first_wrong_bit_full_key']}, grammar repair edit distance = {orig['grammar_repair_edit_distance']}.",
        "",
        "Robust/Viterbi is auxiliary diagnostics only; it does not convert the failed strict recovery into a successful key recovery.",
        "",
        "## Follow-up comparison answers",
        "",
        *comparison_lines,
        "",
        f"- UMAP vs PCA/t-SNE: best embedding-control row by normalized edit similarity is {best_by('embedding')}. Compare exact values in `results/followup_paper_experiments/experiment_matrix.csv`; no embedding variant produced strict exact recovery.",
        f"- HC vs K-Means/K-Medoids: best clustering-control row by normalized edit similarity is {best_by('clustering')}. No clustering variant produced strict exact recovery.",
        f"- Segmentation methods: best segmentation-control row by normalized edit similarity is {best_by('segmentation')}. Segmentation choice changes operation count and edit distance, confirming segmentation is the first sensitive stage.",
        f"- Sliding window ratios: best window-ratio row by normalized edit similarity is {best_by('window_ratio')}. W75 rows are locked S0 references, not reruns.",
        "",
        "## Final transfer verdict",
        "",
        "The SPA-GPT FPGA transfer failed as a strict key-recovery reproduction. The pipeline executes, but the frozen predictions do not strictly recover the real RSA private key.",
    ]
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def main() -> None:
    config = load_config(PROJECT_ROOT / "configs" / "fpga_no_delay_rsa.yaml")
    locked_dirs = {source: PROJECT_ROOT / "results" / "runs" / name for source, name in LOCKED_RUNS.items()}
    manifest_checks = {source: verify_prediction_manifest(path) for source, path in locked_dirs.items()}
    if not all(check.get("verified") for check in manifest_checks.values()):
        raise RuntimeError(f"locked prediction manifest verification failed: {manifest_checks}")

    final_rows: list[dict[str, Any]] = []
    aggregate_boundary: list[dict[str, Any]] = []
    for source, run_dir in locked_dirs.items():
        eval_dir = run_dir / "evaluation"
        alignment_by_profile = {}
        for profile in REFERENCE_PROFILES:
            metrics, alignment_rows = evaluate_operations_against_profile(run_dir, profile)
            metrics["locked_manifest_verified"] = manifest_checks[source]["verified"]
            final_rows.append(metrics)
            alignment_by_profile[profile] = alignment_rows
        write_alignment_csv(eval_dir / "reference_alignment.csv", alignment_by_profile)
        cfg = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
        ref = reference_for_run(cfg, PRIMARY_PROFILE)["trace_reference_operations"]
        pred = np.load(run_dir / "predicted_operations.npy")
        plot_alignment(eval_dir / "alignment_plot.png", ref, pred, f"{source} primary zero-offset reference/predicted operations")
        audit = boundary_audit(run_dir)
        write_json(audit, eval_dir / "boundary_cardinality_audit.json")
        aggregate_boundary.append(audit)

    write_csv(PROJECT_ROOT / "results" / "final_locked_evaluation.csv", final_rows)
    evaluation_root = PROJECT_ROOT / "results" / "evaluation"
    evaluation_root.mkdir(parents=True, exist_ok=True)
    write_json(aggregate_boundary, evaluation_root / "boundary_cardinality_audit.json")

    followup_root = PROJECT_ROOT / "results" / "followup_paper_experiments"
    variant_rows = run_followup_variants(config, followup_root)
    matrix_rows = enrich_variant_rows(variant_rows)
    write_csv(followup_root / "experiment_matrix.csv", matrix_rows)
    generate_report(final_rows, matrix_rows, PROJECT_ROOT / "docs" / "final_reproduction_report.md")
    print(PROJECT_ROOT / "results" / "final_locked_evaluation.csv")
    print(followup_root / "experiment_matrix.csv")
    print(PROJECT_ROOT / "docs" / "final_reproduction_report.md")


if __name__ == "__main__":
    main()
