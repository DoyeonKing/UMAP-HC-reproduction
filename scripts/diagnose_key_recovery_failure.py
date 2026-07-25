from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import h5py
import numpy as np
from sklearn.metrics import roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from umaphc.recovery import bits_to_hex, strict_square_multiply_decode  # noqa: E402

RUN_ID = "20260725-024725-402468_peakdistance_umap_hierarchical_s0"
DEFAULT_RUN_DIR = PROJECT_ROOT / "results" / "followup_paper_experiments" / "runs" / RUN_ID
DEFAULT_EXT_DIR = PROJECT_ROOT / "results" / "key_recovery_extension" / RUN_ID
DEFAULT_OUT_DIR = PROJECT_ROOT / "results" / "key_recovery_failure_diagnosis" / RUN_ID
DEFAULT_H5 = PROJECT_ROOT.parent / "02_北邮网安-孙绍飞" / "SPA-GPT-reproduction" / "data" / "3-FPGA_noDelay_RSA.h5"

SQUARE = 0
MULTIPLY = 1


def load_extension_module():
    script = PROJECT_ROOT / "scripts" / "key_recovery_extension.py"
    spec = importlib.util.spec_from_file_location("key_recovery_extension_for_diagnosis", script)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import {script}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json(data: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, sort_keys=True), encoding="utf-8")


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def true_bits_from_h5(path: Path) -> str:
    with h5py.File(path, "r") as handle:
        values = np.asarray(handle["/metadata/D"][...], dtype=np.uint8).reshape(-1)
    return "".join(str((int(byte) >> shift) & 1) for byte in values for shift in range(7, -1, -1))


def reference_operations_from_bits(bits: str) -> np.ndarray:
    ops: list[int] = []
    for ch in bits:
        ops.append(SQUARE)
        if ch == "1":
            ops.append(MULTIPLY)
    # Frozen S2 is evaluated against the post-initialization operation stream:
    # the explicit S,M for the first 1 bit is removed, then strict decoding
    # prepends that public leading 1 during post-hoc evaluation.
    return np.asarray(ops[2:], dtype=np.int8)


def compare_bits(recovered: str, truth: str) -> dict[str, Any]:
    n = min(len(recovered), len(truth))
    matches = [recovered[i] == truth[i] for i in range(n)]
    first = next((i for i, ok in enumerate(matches) if not ok), None)
    return {
        "decoded_bit_count": len(recovered),
        "bit_accuracy": (sum(matches) / n if n else 0.0),
        "complete_key_exact": recovered == truth,
        "first_wrong_bit": first,
    }


def levenshtein_alignment(reference: np.ndarray, predicted: np.ndarray) -> list[dict[str, Any]]:
    n, m = len(reference), len(predicted)
    dp = np.zeros((n + 1, m + 1), dtype=np.int32)
    for i in range(1, n + 1):
        dp[i, 0] = i
    for j in range(1, m + 1):
        dp[0, j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            dp[i, j] = min(
                dp[i - 1, j] + 1,
                dp[i, j - 1] + 1,
                dp[i - 1, j - 1] + int(reference[i - 1] != predicted[j - 1]),
            )
    rows: list[dict[str, Any]] = []
    i, j = n, m
    while i or j:
        if i and j and dp[i, j] == dp[i - 1, j - 1] + int(reference[i - 1] != predicted[j - 1]):
            edit_type = "match" if reference[i - 1] == predicted[j - 1] else "substitution"
            rows.append(
                {
                    "reference_index": i - 1,
                    "predicted_index": j - 1,
                    "reference_operation": int(reference[i - 1]),
                    "predicted_operation": int(predicted[j - 1]),
                    "edit_type": edit_type,
                }
            )
            i -= 1
            j -= 1
        elif j and dp[i, j] == dp[i, j - 1] + 1:
            rows.append(
                {
                    "reference_index": None,
                    "predicted_index": j - 1,
                    "reference_operation": None,
                    "predicted_operation": int(predicted[j - 1]),
                    "edit_type": "insertion",
                }
            )
            j -= 1
        else:
            rows.append(
                {
                    "reference_index": i - 1,
                    "predicted_index": None,
                    "reference_operation": int(reference[i - 1]),
                    "predicted_operation": None,
                    "edit_type": "deletion",
                }
            )
            i -= 1
    rows.reverse()
    return rows


def load_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def load_top1_cost(ext_dir: Path) -> float:
    with (ext_dir / "topk_candidates.jsonl").open("r", encoding="utf-8") as handle:
        first = json.loads(handle.readline())
    return float(first["total_cost"])


def event_counts(events: list[dict[str, Any]], predicted_ops: np.ndarray) -> dict[str, Any]:
    insertions = sum(1 for item in events if item["edit_type"] == "extra")
    deletions = sum(1 for item in events if item["edit_type"] == "missing")
    substitutions = 0
    for item in events:
        if item["edit_type"] == "match" and item["observed_index"] is not None:
            obs = int(item["observed_index"])
            expected = int(item["expected_operation"])
            if int(predicted_ops[obs]) != expected:
                substitutions += 1
    return {"insertion_count": insertions, "deletion_count": deletions, "substitution_count": substitutions}


def constrained_true_key_path(
    *,
    ext_module: Any,
    true_bits: str,
    probs: np.ndarray,
    predicted_ops: np.ndarray,
    boundaries: np.ndarray,
    labels: np.ndarray,
    confidence_rows: list[dict[str, str]],
    config: dict[str, Any],
    best_candidate_cost: float,
    out_dir: Path,
) -> dict[str, Any]:
    cfg = {
        "max_observed_per_bit": int(config["max_observed_per_bit"]),
        "extra_operation_penalty": float(config["extra_operation_penalty"]),
        "extra_low_confidence_bonus": float(config["extra_low_confidence_bonus"]),
        "missing_operation_penalty": float(config["missing_operation_penalty"]),
    }
    observed_bits = true_bits[1:]
    costs: dict[int, float] = {0: 0.0}
    backrefs: list[dict[int, tuple[int, float, dict[str, Any]]]] = []
    first_unreachable_bit = None
    for bit_offset, bit_char in enumerate(observed_bits):
        pattern = [SQUARE] if bit_char == "0" else [SQUARE, MULTIPLY]
        next_costs: dict[int, float] = {}
        next_backrefs: dict[int, tuple[int, float, dict[str, Any]]] = {}
        for start_pos, base_cost in costs.items():
            max_end = min(probs.shape[0], start_pos + cfg["max_observed_per_bit"])
            for end in range(start_pos, max_end + 1):
                cost, detail = ext_module.token_cost(pattern, probs, start_pos, end, cfg)
                if not math.isfinite(cost):
                    continue
                total = base_cost + cost
                if end not in next_costs or total < next_costs[end]:
                    next_costs[end] = total
                    next_backrefs[end] = (start_pos, float(cost), detail)
        if not next_costs:
            first_unreachable_bit = bit_offset + 1
            break
        costs = next_costs
        backrefs.append(next_backrefs)
    total_cost = math.inf
    final_pos: int | None = None
    if first_unreachable_bit is None:
        for pos, base_cost in costs.items():
            tail_cost = 0.0
            for obs in range(pos, probs.shape[0]):
                margin = abs(float(probs[obs, 0] - probs[obs, 1]))
                tail_cost += cfg["extra_operation_penalty"] + cfg["extra_low_confidence_bonus"] * (1.0 - margin)
            candidate_cost = base_cost + tail_cost
            if candidate_cost < total_cost:
                total_cost = candidate_cost
                final_pos = pos
    bit_events: list[tuple[int, str, int, int, dict[str, Any]]] = []
    if first_unreachable_bit is None and final_pos is not None:
        pos = final_pos
        for bit_offset in range(len(backrefs) - 1, -1, -1):
            prev_pos, _cost, detail = backrefs[bit_offset][pos]
            bit_events.append((bit_offset + 1, observed_bits[bit_offset], prev_pos, pos, detail))
            pos = prev_pos
        bit_events.reverse()
    observation_cost = 0.0
    insertion_cost = 0.0
    deletion_cost = 0.0
    all_events: list[dict[str, Any]] = []
    rows: list[dict[str, Any]] = []
    for bit_index, bit_char, start_pos, end, detail in bit_events:
        for event in detail["events"]:
            event = dict(event)
            event["bit_index"] = bit_index
            event["bit"] = int(bit_char)
            all_events.append(event)
            if event["edit_type"] == "match":
                observation_cost += float(event["cost"])
            elif event["edit_type"] == "extra":
                insertion_cost += float(event["cost"])
            elif event["edit_type"] == "missing":
                deletion_cost += float(event["cost"])
            obs = event["observed_index"]
            extra: dict[str, Any]
            if obs is None:
                extra = {
                    "segment_start": None,
                    "segment_end": None,
                    "segment_length": None,
                    "cluster_label": None,
                    "predicted_operation": None,
                    "P_S": None,
                    "P_M": None,
                    "confidence_margin": None,
                    "distance_to_S": None,
                    "distance_to_M": None,
                }
            else:
                obs_i = int(obs)
                conf = confidence_rows[obs_i]
                extra = {
                    "segment_start": int(boundaries[obs_i]),
                    "segment_end": int(boundaries[obs_i + 1]),
                    "segment_length": int(boundaries[obs_i + 1] - boundaries[obs_i]),
                    "cluster_label": int(labels[obs_i]),
                    "predicted_operation": int(predicted_ops[obs_i]),
                    "P_S": float(conf["P_S"]),
                    "P_M": float(conf["P_M"]),
                    "confidence_margin": float(conf["confidence_margin"]),
                    "distance_to_S": float(conf["distance_to_S"]),
                    "distance_to_M": float(conf["distance_to_M"]),
                }
            rows.append(
                {
                    "bit_index": bit_index,
                    "bit": int(bit_char),
                    "expected_operation": event["expected_operation"],
                    "observed_index": obs,
                    "edit_type": event["edit_type"],
                    "event_cost": float(event["cost"]),
                    "start_before_bit": start_pos,
                    "end_after_bit": end,
                    **extra,
                }
            )
    if first_unreachable_bit is None and final_pos is not None:
        for obs_i in range(final_pos, probs.shape[0]):
            margin = abs(float(probs[obs_i, 0] - probs[obs_i, 1]))
            cost = cfg["extra_operation_penalty"] + cfg["extra_low_confidence_bonus"] * (1.0 - margin)
            insertion_cost += cost
            conf = confidence_rows[obs_i]
            rows.append(
                {
                    "bit_index": None,
                    "bit": None,
                    "expected_operation": None,
                    "observed_index": obs_i,
                    "edit_type": "tail_extra",
                    "event_cost": float(cost),
                    "start_before_bit": final_pos,
                    "end_after_bit": probs.shape[0],
                    "segment_start": int(boundaries[obs_i]),
                    "segment_end": int(boundaries[obs_i + 1]),
                    "segment_length": int(boundaries[obs_i + 1] - boundaries[obs_i]),
                    "cluster_label": int(labels[obs_i]),
                    "predicted_operation": int(predicted_ops[obs_i]),
                    "P_S": float(conf["P_S"]),
                    "P_M": float(conf["P_M"]),
                    "confidence_margin": float(conf["confidence_margin"]),
                    "distance_to_S": float(conf["distance_to_S"]),
                    "distance_to_M": float(conf["distance_to_M"]),
                }
            )
            all_events.append({"edit_type": "extra", "expected_operation": None, "observed_index": obs_i, "cost": float(cost)})
    fields = list(rows[0].keys()) if rows else []
    with (out_dir / "true_key_alignment.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    counts = event_counts(all_events, predicted_ops)
    summary = {
        "stage": "true_key_constrained_path_audit",
        "created_at_utc": now_utc(),
        "diagnostic_only": True,
        "private_key_values_read": True,
        "true_key_path_reachable": first_unreachable_bit is None,
        "true_key_path_total_cost": float(total_cost) if first_unreachable_bit is None else None,
        "true_key_observation_cost": float(observation_cost),
        "true_key_insertion_cost": float(insertion_cost),
        "true_key_deletion_cost": float(deletion_cost),
        "best_candidate_cost": float(best_candidate_cost),
        "cost_gap_to_best": (float(total_cost - best_candidate_cost) if first_unreachable_bit is None else None),
        **counts,
        "first_unreachable_bit": first_unreachable_bit,
    }
    write_json(summary, out_dir / "true_key_constrained_path_summary.json")
    return summary


def decode_ops_for_oracle(name: str, ops: np.ndarray, truth: str) -> dict[str, Any]:
    decoded = strict_square_multiply_decode(ops, prepend_msb_one=True, expected_bits=None)
    cmp = compare_bits(decoded.recovered_key_bits, truth)
    return {
        "ablation": name,
        "diagnostic_only": True,
        "operation_count": int(ops.size),
        **cmp,
        "syntax_valid": bool(decoded.syntax_valid),
        "first_invalid_operation": (decoded.invalid_positions[0] if decoded.invalid_positions else None),
    }


def oracle_ablations(
    *,
    true_bits: str,
    reference_ops: np.ndarray,
    predicted_ops: np.ndarray,
    alignment_rows: list[dict[str, Any]],
    out_dir: Path,
) -> dict[str, Any]:
    insertion_indices = sorted(int(row["predicted_index"]) for row in alignment_rows if row["edit_type"] == "insertion")
    substitution_pairs = [
        (int(row["predicted_index"]), int(row["reference_operation"]))
        for row in alignment_rows
        if row["edit_type"] == "substitution"
    ]
    remove_mask = np.ones(predicted_ops.size, dtype=bool)
    remove_mask[insertion_indices] = False
    fixed_subs = predicted_ops.copy()
    for idx, ref_op in substitution_pairs:
        fixed_subs[idx] = ref_op
    fixed_both = fixed_subs[remove_mask]
    rows = [
        decode_ops_for_oracle("A_reference_operations_to_strict", reference_ops, true_bits),
        decode_ops_for_oracle("B_remove_3_predicted_insertions_only", predicted_ops[remove_mask], true_bits),
        decode_ops_for_oracle("C_fix_33_substitutions_only", fixed_subs, true_bits),
        decode_ops_for_oracle("D_remove_insertions_and_fix_substitutions", fixed_both, true_bits),
    ]
    with (out_dir / "oracle_ablation_results.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "stage": "posthoc_oracle_ablation",
        "created_at_utc": now_utc(),
        "diagnostic_only": True,
        "private_key_values_read": True,
        "insertion_indices": insertion_indices,
        "substitution_count": len(substitution_pairs),
        "results": rows,
    }
    write_json(summary, out_dir / "oracle_ablation_summary.json")
    return summary


def calibration_audit(
    *,
    probs: np.ndarray,
    predicted_ops: np.ndarray,
    alignment_rows: list[dict[str, Any]],
    confidence_rows: list[dict[str, str]],
    boundaries: np.ndarray,
    labels: np.ndarray,
    out_dir: Path,
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    substitution_rows: list[dict[str, Any]] = []
    y_true: list[int] = []
    p_m: list[float] = []
    nll_terms: list[float] = []
    brier_terms: list[float] = []
    high_conf_threshold = 0.80
    for row in alignment_rows:
        if row["predicted_index"] is None or row["reference_operation"] is None:
            continue
        idx = int(row["predicted_index"])
        true_op = int(row["reference_operation"])
        pred_op = int(predicted_ops[idx])
        conf = confidence_rows[idx]
        p_s_val = float(conf["P_S"])
        p_m_val = float(conf["P_M"])
        true_prob = p_s_val if true_op == SQUARE else p_m_val
        confidence = max(p_s_val, p_m_val)
        correct = pred_op == true_op
        out_row = {
            "predicted_index": idx,
            "reference_index": row["reference_index"],
            "edit_type": row["edit_type"],
            "true_operation": true_op,
            "predicted_operation": pred_op,
            "correct": correct,
            "P_S": p_s_val,
            "P_M": p_m_val,
            "true_operation_probability": true_prob,
            "predicted_confidence": confidence,
            "confidence_margin": float(conf["confidence_margin"]),
            "distance_to_S": float(conf["distance_to_S"]),
            "distance_to_M": float(conf["distance_to_M"]),
            "segment_start": int(boundaries[idx]),
            "segment_end": int(boundaries[idx + 1]),
            "segment_length": int(boundaries[idx + 1] - boundaries[idx]),
            "segment_length_zscore": float(conf["segment_length_zscore"]),
            "cluster_label": int(labels[idx]),
        }
        rows.append(out_row)
        if row["edit_type"] == "substitution":
            substitution_rows.append(out_row)
        y_true.append(1 if true_op == MULTIPLY else 0)
        p_m.append(p_m_val)
        nll_terms.append(-math.log(max(true_prob, 1.0e-12)))
        brier_terms.append((p_m_val - (1 if true_op == MULTIPLY else 0)) ** 2)
    with (out_dir / "soft_score_calibration.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    with (out_dir / "substitution_soft_scores.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(substitution_rows[0].keys()) if substitution_rows else list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(substitution_rows)
    bins: list[dict[str, Any]] = []
    for bin_idx in range(10):
        lo = bin_idx / 10.0
        hi = (bin_idx + 1) / 10.0
        selected = [
            item
            for item in rows
            if (
                lo <= item["predicted_confidence"] < hi
                or (bin_idx == 9 and lo <= item["predicted_confidence"] <= hi)
            )
        ]
        bins.append(
            {
                "bin": bin_idx,
                "confidence_min": lo,
                "confidence_max": hi,
                "count": len(selected),
                "mean_confidence": float(np.mean([item["predicted_confidence"] for item in selected])) if selected else None,
                "accuracy": float(np.mean([bool(item["correct"]) for item in selected])) if selected else None,
                "mean_P_M": float(np.mean([item["P_M"] for item in selected])) if selected else None,
                "observed_M_rate": float(np.mean([item["true_operation"] == MULTIPLY for item in selected])) if selected else None,
            }
        )
    with (out_dir / "soft_score_calibration_bins.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(bins[0].keys()))
        writer.writeheader()
        writer.writerows(bins)
    correct_conf = [item["predicted_confidence"] for item in rows if item["correct"]]
    wrong_conf = [item["predicted_confidence"] for item in rows if not item["correct"]]
    summary = {
        "stage": "soft_score_calibration_audit",
        "created_at_utc": now_utc(),
        "diagnostic_only": True,
        "private_key_values_read": True,
        "labeled_operation_count": len(rows),
        "correct_operation_count": len(correct_conf),
        "wrong_operation_count": len(wrong_conf),
        "mean_confidence_correct_operations": float(np.mean(correct_conf)) if correct_conf else None,
        "mean_confidence_wrong_operations": float(np.mean(wrong_conf)) if wrong_conf else None,
        "wrong_but_high_confidence_threshold": high_conf_threshold,
        "wrong_but_high_confidence_count": int(sum(1 for value in wrong_conf if value >= high_conf_threshold)),
        "nll": float(np.mean(nll_terms)) if nll_terms else None,
        "brier_score": float(np.mean(brier_terms)) if brier_terms else None,
        "roc_auc": float(roc_auc_score(y_true, p_m)) if len(set(y_true)) == 2 else None,
        "substitution_point_count": len(substitution_rows),
        "calibration_bins_path": str(out_dir / "soft_score_calibration_bins.csv"),
        "substitution_points_path": str(out_dir / "substitution_soft_scores.csv"),
    }
    write_json(summary, out_dir / "soft_score_calibration_summary.json")
    return summary


@dataclass
class BeamState:
    bits: str
    cost: float
    pos: int


def beam_pruning_audit(
    *,
    ext_module: Any,
    true_bits: str,
    probs: np.ndarray,
    config: dict[str, Any],
    out_dir: Path,
) -> dict[str, Any]:
    cfg = {
        "max_observed_per_bit": int(config["max_observed_per_bit"]),
        "extra_operation_penalty": float(config["extra_operation_penalty"]),
        "extra_low_confidence_bonus": float(config["extra_low_confidence_bonus"]),
        "missing_operation_penalty": float(config["missing_operation_penalty"]),
    }
    top_k = int(config["top_k"])
    truth_suffix = true_bits[1:]
    beam = [BeamState("", 0.0, 0)]
    rows: list[dict[str, Any]] = []
    first_pruned = None
    for bit_index in range(len(truth_suffix)):
        next_beam: list[BeamState] = []
        for cand in beam:
            for bit, pattern in [(0, [SQUARE]), (1, [SQUARE, MULTIPLY])]:
                max_end = min(probs.shape[0], cand.pos + cfg["max_observed_per_bit"])
                for end in range(cand.pos, max_end + 1):
                    cost, _detail = ext_module.token_cost(pattern, probs, cand.pos, end, cfg)
                    if math.isfinite(cost):
                        next_beam.append(BeamState(cand.bits + str(bit), cand.cost + cost, end))
        next_beam.sort(key=lambda item: (item.cost, item.bits, item.pos))
        true_prefix = truth_suffix[: bit_index + 1]
        true_matches = [(rank, item) for rank, item in enumerate(next_beam, start=1) if item.bits == true_prefix]
        best_cost = float(next_beam[0].cost) if next_beam else math.inf
        if true_matches:
            rank, state = true_matches[0]
            survives = rank <= top_k
            true_cost = float(state.cost)
            gap = true_cost - best_cost
        else:
            rank = None
            survives = False
            true_cost = None
            gap = None
        rows.append(
            {
                "bit_index": bit_index + 1,
                "true_bit": int(truth_suffix[bit_index]),
                "candidate_count_before_pruning": len(next_beam),
                "true_prefix_present_before_pruning": bool(true_matches),
                "rank_before_pruning": rank,
                "true_prefix_cost": true_cost,
                "best_cost_before_pruning": best_cost,
                "cost_gap_before_pruning": gap,
                "survives_after_pruning": survives,
            }
        )
        if not survives and first_pruned is None:
            first_pruned = bit_index + 1
        beam = next_beam[:top_k]
    with (out_dir / "true_prefix_survival.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    prune_row = next((row for row in rows if row["bit_index"] == first_pruned), None) if first_pruned else None
    summary = {
        "stage": "beam_pruning_audit",
        "created_at_utc": now_utc(),
        "diagnostic_only": True,
        "private_key_values_read": True,
        "top_k": top_k,
        "first_true_prefix_pruned_bit": first_pruned,
        "rank_before_pruning": (prune_row["rank_before_pruning"] if prune_row else None),
        "cost_gap_at_pruning": (prune_row["cost_gap_before_pruning"] if prune_row else None),
        "true_prefix_survived_all_bits": first_pruned is None,
    }
    write_json(summary, out_dir / "beam_pruning_summary.json")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", default=str(DEFAULT_RUN_DIR))
    parser.add_argument("--extension-dir", default=str(DEFAULT_EXT_DIR))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--h5-path", default=str(DEFAULT_H5))
    args = parser.parse_args()

    run_dir = Path(args.run_dir).resolve()
    ext_dir = Path(args.extension_dir).resolve()
    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    ext_module = load_extension_module()
    true_bits = true_bits_from_h5(Path(args.h5_path))
    predicted_ops = np.asarray(np.load(run_dir / "predicted_operations.npy"), dtype=np.int8).reshape(-1)
    boundaries = np.asarray(np.load(run_dir / "boundaries.npy"), dtype=np.int64).reshape(-1)
    labels = np.asarray(np.load(run_dir / "cluster_labels.npy")).reshape(-1)
    probs = np.asarray(np.load(ext_dir / "operation_soft_scores.npy"), dtype=np.float64)
    config = read_json(ext_dir / "recovery_config.json")
    confidence_rows = load_csv_rows(ext_dir / "operation_confidence.csv")
    best_candidate_cost = load_top1_cost(ext_dir)
    reference_ops = reference_operations_from_bits(true_bits)
    alignment_rows = levenshtein_alignment(reference_ops, predicted_ops)

    true_path = constrained_true_key_path(
        ext_module=ext_module,
        true_bits=true_bits,
        probs=probs,
        predicted_ops=predicted_ops,
        boundaries=boundaries,
        labels=labels,
        confidence_rows=confidence_rows,
        config=config,
        best_candidate_cost=best_candidate_cost,
        out_dir=out_dir,
    )
    ablation = oracle_ablations(
        true_bits=true_bits,
        reference_ops=reference_ops,
        predicted_ops=predicted_ops,
        alignment_rows=alignment_rows,
        out_dir=out_dir,
    )
    calibration = calibration_audit(
        probs=probs,
        predicted_ops=predicted_ops,
        alignment_rows=alignment_rows,
        confidence_rows=confidence_rows,
        boundaries=boundaries,
        labels=labels,
        out_dir=out_dir,
    )
    beam = beam_pruning_audit(
        ext_module=ext_module,
        true_bits=true_bits,
        probs=probs,
        config=config,
        out_dir=out_dir,
    )
    formal_results = {
        "hard_label_top1_bit_accuracy": 0.728515625,
        "soft_score_top1_bit_accuracy": 0.634765625,
        "top1000_hit": False,
        "public_verification_available": False,
        "complete_key_exact": False,
    }
    summary = {
        "stage": "key_recovery_failure_diagnosis",
        "created_at_utc": now_utc(),
        "run_id": RUN_ID,
        "diagnostic_only": True,
        "private_key_values_read": True,
        "does_not_modify_locked_runs": True,
        "does_not_generate_or_rerank_generic_candidates": True,
        "formal_frozen_results_retained": formal_results,
        "true_key_constrained_path": true_path,
        "oracle_ablation": ablation,
        "soft_score_calibration": calibration,
        "beam_pruning": beam,
    }
    write_json(summary, out_dir / "diagnosis_summary.json")
    print(json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
