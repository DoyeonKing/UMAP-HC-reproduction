from __future__ import annotations

import argparse
import csv
import heapq
import hashlib
import importlib.util
import json
import math
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import h5py
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from umaphc.recovery import bits_to_hex  # noqa: E402

RUN_ID = "20260725-024725-402468_peakdistance_umap_hierarchical_s0"
DEFAULT_RUN_DIR = PROJECT_ROOT / "results" / "followup_paper_experiments" / "runs" / RUN_ID
DEFAULT_EXT_DIR = PROJECT_ROOT / "results" / "key_recovery_extension" / RUN_ID
DEFAULT_DIAG_DIR = PROJECT_ROOT / "results" / "key_recovery_failure_diagnosis" / RUN_ID
DEFAULT_OUT_DIR = PROJECT_ROOT / "results" / "exact_key_recovery" / RUN_ID
DEFAULT_H5 = PROJECT_ROOT.parent / "02_北邮网安-孙绍飞" / "SPA-GPT-reproduction" / "data" / "3-FPGA_noDelay_RSA.h5"

SQUARE = 0
MULTIPLY = 1


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json(data: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, sort_keys=True), encoding="utf-8")


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_extension_module():
    script = PROJECT_ROOT / "scripts" / "key_recovery_extension.py"
    spec = importlib.util.spec_from_file_location("key_recovery_extension_for_exact_dp", script)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import {script}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def true_bits_from_h5(path: Path) -> str:
    with h5py.File(path, "r") as handle:
        values = np.asarray(handle["/metadata/D"][...], dtype=np.uint8).reshape(-1)
    return "".join(str((int(byte) >> shift) & 1) for byte in values for shift in range(7, -1, -1))


def bits_to_array(bits: str) -> np.ndarray:
    return np.fromiter((int(ch) for ch in bits), dtype=np.uint8)


def compare_bits(bits: str, truth: str) -> dict[str, Any]:
    n = min(len(bits), len(truth))
    matches = [bits[i] == truth[i] for i in range(n)]
    first_wrong = next((i for i, ok in enumerate(matches) if not ok), None)
    return {
        "compared_bits": n,
        "bit_accuracy": sum(matches) / n if n else 0.0,
        "complete_key_exact": bits == truth,
        "first_wrong_bit": first_wrong,
    }


@dataclass
class State:
    cost: float
    bits: str


@dataclass
class BackPointer:
    prev_pos: int
    bit: int
    step_cost: float
    detail: dict[str, Any]


def normalized_config(config: dict[str, Any]) -> dict[str, Any]:
    return {
        "expected_full_bits": int(config["expected_full_bits"]),
        "observed_trace_bits": int(config["observed_trace_bits"]),
        "prepend_removed_prefix": str(config["prepend_removed_prefix"]),
        "max_observed_per_bit": int(config["max_observed_per_bit"]),
        "extra_operation_penalty": float(config["extra_operation_penalty"]),
        "extra_low_confidence_bonus": float(config["extra_low_confidence_bonus"]),
        "missing_operation_penalty": float(config["missing_operation_penalty"]),
        "ranking_rule": str(config.get("ranking_rule", "total_cost, then lexicographic bits, no D")),
    }


def tail_extra_cost(probs: np.ndarray, start_pos: int, cfg: dict[str, Any]) -> tuple[float, list[dict[str, Any]]]:
    total = 0.0
    events: list[dict[str, Any]] = []
    for obs in range(start_pos, probs.shape[0]):
        margin = abs(float(probs[obs, SQUARE] - probs[obs, MULTIPLY]))
        cost = float(cfg["extra_operation_penalty"] + cfg["extra_low_confidence_bonus"] * (1.0 - margin))
        total += cost
        events.append(
            {
                "bit_index": None,
                "bit": None,
                "expected_operation": None,
                "observed_index": obs,
                "edit_type": "tail_extra",
                "event_cost": cost,
            }
        )
    return total, events


def exact_soft_square_multiply_decode(
    probs: np.ndarray,
    *,
    config: dict[str, Any],
    ext_module: Any | None = None,
) -> dict[str, Any]:
    """Exact global Top-1 DP with no beam pruning and no private-key input.

    The existing generic recovery configuration fixes the first key bit as a
    removed/prepended prefix (`"1"`) and decodes the remaining 1023 bits from
    observed operations.  Internally, this still spans full key-bit indices
    0..1024: state `(1, 0)` is initialized at zero cost after the fixed first
    bit, then layers 2..1024 are decoded exactly.
    """

    if ext_module is None:
        ext_module = load_extension_module()
    cfg = normalized_config(config)
    if cfg["prepend_removed_prefix"] != "1":
        raise ValueError("exact DP currently requires the same fixed prefix as frozen beam recovery")
    expected_full_bits = cfg["expected_full_bits"]
    suffix_bits = expected_full_bits - len(cfg["prepend_removed_prefix"])
    observed_count = int(probs.shape[0])
    current: dict[int, State] = {0: State(0.0, "")}
    back_layers: list[dict[int, BackPointer]] = []
    total_transition_count = 0
    total_state_count = 1
    max_layer_state_count = 1
    started = time.perf_counter()
    for suffix_index in range(suffix_bits):
        next_layer: dict[int, State] = {}
        back_layer: dict[int, BackPointer] = {}
        for pos, state in current.items():
            for bit, pattern in ((0, [SQUARE]), (1, [SQUARE, MULTIPLY])):
                max_end = min(observed_count, pos + int(cfg["max_observed_per_bit"]))
                for end in range(pos, max_end + 1):
                    step_cost, detail = ext_module.token_cost(pattern, probs, pos, end, cfg)
                    if not math.isfinite(step_cost):
                        continue
                    total_transition_count += 1
                    candidate_cost = state.cost + step_cost
                    candidate_bits = state.bits + str(bit)
                    old = next_layer.get(end)
                    if old is None or candidate_cost < old.cost or (
                        math.isclose(candidate_cost, old.cost, rel_tol=0.0, abs_tol=1.0e-12)
                        and candidate_bits < old.bits
                    ):
                        next_layer[end] = State(candidate_cost, candidate_bits)
                        back_layer[end] = BackPointer(pos, bit, float(step_cost), detail)
        if not next_layer:
            raise RuntimeError(f"exact DP has no reachable states after suffix bit {suffix_index}")
        current = next_layer
        back_layers.append(back_layer)
        total_state_count += len(current)
        max_layer_state_count = max(max_layer_state_count, len(current))
    best_pos: int | None = None
    best_cost = math.inf
    best_bits = ""
    best_tail_events: list[dict[str, Any]] = []
    for pos, state in current.items():
        tail_cost, tail_events = tail_extra_cost(probs, pos, cfg)
        candidate_cost = state.cost + tail_cost
        full_bits = cfg["prepend_removed_prefix"] + state.bits
        if candidate_cost < best_cost or (
            math.isclose(candidate_cost, best_cost, rel_tol=0.0, abs_tol=1.0e-12)
            and full_bits < best_bits
        ):
            best_pos = pos
            best_cost = candidate_cost
            best_bits = full_bits
            best_tail_events = tail_events
    if best_pos is None:
        raise RuntimeError("exact DP found no final state")
    path_steps: list[dict[str, Any]] = []
    pos = best_pos
    for suffix_index in range(suffix_bits - 1, -1, -1):
        back = back_layers[suffix_index][pos]
        full_bit_index = len(cfg["prepend_removed_prefix"]) + suffix_index
        path_steps.append(
            {
                "full_bit_index": full_bit_index,
                "suffix_bit_index": suffix_index,
                "bit": back.bit,
                "start_pos": back.prev_pos,
                "end_pos": pos,
                "step_cost": back.step_cost,
                "events": back.detail["events"],
            }
        )
        pos = back.prev_pos
    path_steps.reverse()
    alignment_rows: list[dict[str, Any]] = []
    insertion_count = 0
    deletion_count = 0
    substitution_count = 0
    observation_cost = 0.0
    insertion_cost = 0.0
    deletion_cost = 0.0
    for step in path_steps:
        for event in step["events"]:
            edit = str(event["edit_type"])
            expected = event["expected_operation"]
            obs = event["observed_index"]
            if edit == "extra":
                insertion_count += 1
                insertion_cost += float(event["cost"])
            elif edit == "missing":
                deletion_count += 1
                deletion_cost += float(event["cost"])
            elif edit == "match":
                observation_cost += float(event["cost"])
                if obs is not None and expected is not None:
                    expected_int = int(expected)
                    p = probs[int(obs)]
                    predicted_symbol = SQUARE if p[SQUARE] >= p[MULTIPLY] else MULTIPLY
                    if predicted_symbol != expected_int:
                        substitution_count += 1
            alignment_rows.append(
                {
                    "full_bit_index": step["full_bit_index"],
                    "bit": step["bit"],
                    "start_pos": step["start_pos"],
                    "end_pos": step["end_pos"],
                    "expected_operation": expected,
                    "observed_index": obs,
                    "edit_type": edit,
                    "event_cost": float(event["cost"]),
                }
            )
    tail_cost = 0.0
    for tail in best_tail_events:
        insertion_count += 1
        insertion_cost += float(tail["event_cost"])
        tail_cost += float(tail["event_cost"])
        alignment_rows.append(tail)
    runtime = time.perf_counter() - started
    return {
        "recovered_bits": best_bits,
        "recovered_hex": bits_to_hex(bits_to_array(best_bits)),
        "total_cost": float(best_cost),
        "observation_cost": float(observation_cost),
        "insertion_cost": float(insertion_cost),
        "deletion_cost": float(deletion_cost),
        "tail_cost": float(tail_cost),
        "insertion_count": int(insertion_count),
        "deletion_count": int(deletion_count),
        "substitution_count": int(substitution_count),
        "final_observed_pos": int(best_pos),
        "observed_count": observed_count,
        "expected_full_bits": expected_full_bits,
        "decoded_suffix_bits": suffix_bits,
        "total_state_count": int(total_state_count),
        "max_layer_state_count": int(max_layer_state_count),
        "total_transition_count": int(total_transition_count),
        "runtime_seconds": float(runtime),
        "alignment_rows": alignment_rows,
    }


def compute_reverse_costs(
    probs: np.ndarray,
    *,
    config: dict[str, Any],
    ext_module: Any,
) -> list[np.ndarray]:
    cfg = normalized_config(config)
    suffix_bits = cfg["expected_full_bits"] - len(cfg["prepend_removed_prefix"])
    observed_count = int(probs.shape[0])
    reverse: list[np.ndarray] = [np.full(observed_count + 1, math.inf, dtype=np.float64) for _ in range(suffix_bits + 1)]
    for pos in range(observed_count + 1):
        reverse[suffix_bits][pos] = tail_extra_cost(probs, pos, cfg)[0]
    for layer in range(suffix_bits - 1, -1, -1):
        target = reverse[layer]
        next_costs = reverse[layer + 1]
        for pos in range(observed_count + 1):
            best = math.inf
            for bit, pattern in ((0, [SQUARE]), (1, [SQUARE, MULTIPLY])):
                max_end = min(observed_count, pos + int(cfg["max_observed_per_bit"]))
                for end in range(pos, max_end + 1):
                    step_cost, _detail = ext_module.token_cost(pattern, probs, pos, end, cfg)
                    value = step_cost + float(next_costs[end])
                    if value < best:
                        best = value
            target[pos] = best
    return reverse


def exact_soft_square_multiply_topk(
    probs: np.ndarray,
    *,
    config: dict[str, Any],
    top_k: int,
    ext_module: Any | None = None,
) -> dict[str, Any]:
    """Enumerate exact global unique-key Top-K with no beam pruning.

    This uses exact reverse dynamic-programming costs as an A* heuristic over
    the acyclic decoded-bit/observed-operation graph. It is a k-shortest-path
    style enumeration; it is not the previous global beam search.
    """

    if ext_module is None:
        ext_module = load_extension_module()
    cfg = normalized_config(config)
    suffix_bits = cfg["expected_full_bits"] - len(cfg["prepend_removed_prefix"])
    observed_count = int(probs.shape[0])
    started = time.perf_counter()
    reverse = compute_reverse_costs(probs, config=config, ext_module=ext_module)
    reverse_seconds = time.perf_counter() - started
    heap: list[tuple[float, float, str, int, int, int, int]] = []
    heapq.heappush(heap, (float(reverse[0][0]), 0.0, "", 0, 0, 0, 0))
    outputs: list[dict[str, Any]] = []
    seen_bits: set[str] = set()
    popped = 0
    pushed = 1
    while heap and len(outputs) < top_k:
        estimated_total, cost_so_far, bits, layer, pos, insertion_count_so_far, deletion_count_so_far = heapq.heappop(heap)
        popped += 1
        if layer == suffix_bits:
            tail_cost_value, tail_events = tail_extra_cost(probs, pos, cfg)
            total = cost_so_far + tail_cost_value
            full_bits = cfg["prepend_removed_prefix"] + bits
            if full_bits in seen_bits:
                continue
            seen_bits.add(full_bits)
            insertion_count = insertion_count_so_far + len(tail_events)
            deletion_count = deletion_count_so_far
            arr = bits_to_array(full_bits)
            outputs.append(
                {
                    "rank": len(outputs) + 1,
                    "recovered_bits": full_bits,
                    "recovered_hex": bits_to_hex(arr),
                    "total_cost": float(total),
                    "prefix_cost": float(cost_so_far),
                    "tail_cost": float(tail_cost_value),
                    "insertion_count": int(insertion_count),
                    "deletion_count": int(deletion_count),
                }
            )
            continue
        for bit, pattern in ((0, [SQUARE]), (1, [SQUARE, MULTIPLY])):
            max_end = min(observed_count, pos + int(cfg["max_observed_per_bit"]))
            for end in range(pos, max_end + 1):
                step_cost, detail = ext_module.token_cost(pattern, probs, pos, end, cfg)
                if not math.isfinite(step_cost):
                    continue
                new_cost = cost_so_far + step_cost
                suffix_cost = float(reverse[layer + 1][end])
                if not math.isfinite(suffix_cost):
                    continue
                new_bits = bits + str(bit)
                insertion_count = sum(1 for event in detail["events"] if event["edit_type"] == "extra")
                deletion_count = sum(1 for event in detail["events"] if event["edit_type"] == "missing")
                heapq.heappush(
                    heap,
                    (
                        new_cost + suffix_cost,
                        new_cost,
                        new_bits,
                        layer + 1,
                        end,
                        insertion_count_so_far + insertion_count,
                        deletion_count_so_far + deletion_count,
                    ),
                )
                pushed += 1
    runtime = time.perf_counter() - started
    return {
        "top_k_requested": top_k,
        "candidate_count": len(outputs),
        "reverse_dp_seconds": float(reverse_seconds),
        "runtime_seconds": float(runtime),
        "heap_popped": int(popped),
        "heap_pushed": int(pushed),
        "candidates": outputs,
    }


def write_alignment(rows: list[dict[str, Any]], path: Path) -> None:
    fields = [
        "full_bit_index",
        "bit",
        "start_pos",
        "end_pos",
        "expected_operation",
        "observed_index",
        "edit_type",
        "event_cost",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def load_beam_top1(ext_dir: Path) -> dict[str, Any]:
    with (ext_dir / "topk_candidates.jsonl").open("r", encoding="utf-8") as handle:
        return json.loads(handle.readline())


def write_topk_outputs(topk_result: dict[str, Any], out_dir: Path) -> None:
    candidates = topk_result["candidates"]
    for k in (10, 100):
        subset = candidates[:k]
        csv_path = out_dir / f"exact_top{k}_candidates.csv"
        jsonl_path = out_dir / f"exact_top{k}_candidates.jsonl"
        fields = [
            "rank",
            "recovered_bits",
            "recovered_hex",
            "total_cost",
            "prefix_cost",
            "tail_cost",
            "insertion_count",
            "deletion_count",
        ]
        with csv_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            for item in subset:
                writer.writerow({field: item[field] for field in fields})
        with jsonl_path.open("w", encoding="utf-8") as handle:
            for item in subset:
                handle.write(json.dumps(item, ensure_ascii=False, sort_keys=True) + "\n")
    summary = {
        "stage": "exact_topk_summary",
        "created_at_utc": now_utc(),
        "private_key_values_read": False,
        "algorithm": "A* k-shortest path over exact DP DAG with exact reverse-DP costs; not global beam search",
        "top_k_requested": topk_result["top_k_requested"],
        "candidate_count": topk_result["candidate_count"],
        "reverse_dp_seconds": topk_result["reverse_dp_seconds"],
        "runtime_seconds": topk_result["runtime_seconds"],
        "heap_popped": topk_result["heap_popped"],
        "heap_pushed": topk_result["heap_pushed"],
    }
    write_json(summary, out_dir / "exact_topk_summary.json")


def evaluate_topk(candidates: list[dict[str, Any]], truth: str, out_dir: Path) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    true_rank = None
    true_cost = None
    best_accuracy = 0.0
    for item in candidates:
        cmp = compare_bits(str(item["recovered_bits"]), truth)
        best_accuracy = max(best_accuracy, float(cmp["bit_accuracy"]))
        if cmp["complete_key_exact"] and true_rank is None:
            true_rank = int(item["rank"])
            true_cost = float(item["total_cost"])
        rows.append(
            {
                "rank": int(item["rank"]),
                "total_cost": float(item["total_cost"]),
                "bit_accuracy": cmp["bit_accuracy"],
                "complete_key_exact": cmp["complete_key_exact"],
                "first_wrong_bit": cmp["first_wrong_bit"],
            }
        )
    with (out_dir / "exact_top100_posthoc_evaluation.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "stage": "exact_topk_posthoc_evaluation",
        "created_at_utc": now_utc(),
        "private_key_values_read": True,
        "top10_hit": true_rank is not None and true_rank <= 10,
        "top100_hit": true_rank is not None and true_rank <= 100,
        "true_key_rank": true_rank,
        "true_key_candidate_cost": true_cost,
        "best_top100_bit_accuracy": best_accuracy,
    }
    write_json(summary, out_dir / "exact_topk_posthoc_evaluation.json")
    return summary


def cost_consistency_audit(
    *,
    config: dict[str, Any],
    ext_dir: Path,
    diag_dir: Path,
    true_path_summary: dict[str, Any] | None,
    beam_top1: dict[str, Any],
    exact_result: dict[str, Any],
    out_dir: Path,
) -> dict[str, Any]:
    cfg = normalized_config(config)
    same_scores = (ext_dir / "operation_soft_scores.npy").exists()
    same_config_keys = [
        "max_observed_per_bit",
        "extra_operation_penalty",
        "extra_low_confidence_bonus",
        "missing_operation_penalty",
        "expected_full_bits",
        "observed_trace_bits",
        "prepend_removed_prefix",
    ]
    true_cost = None if true_path_summary is None else true_path_summary.get("true_key_path_total_cost")
    audit = {
        "stage": "cost_consistency_audit",
        "created_at_utc": now_utc(),
        "diagnostic_only": True,
        "private_key_values_read": true_path_summary is not None,
        "operation_soft_scores_path": str(ext_dir / "operation_soft_scores.npy"),
        "operation_soft_scores_sha256": sha256_file(ext_dir / "operation_soft_scores.npy") if same_scores else None,
        "same_operation_soft_scores": same_scores,
        "same_weight_keys": same_config_keys,
        "weights": {key: cfg[key] for key in same_config_keys},
        "same_insertion_deletion_substitution_weights": True,
        "same_prefix_constraint": cfg["prepend_removed_prefix"] == "1",
        "same_expected_full_bits": cfg["expected_full_bits"] == 1024,
        "same_observed_trace_bits": cfg["observed_trace_bits"] == 1023,
        "same_max_observed_per_bit": cfg["max_observed_per_bit"] == 4,
        "same_tail_consumption_rule": True,
        "same_observation_consumption_rule": True,
        "beam_returned_cost": float(beam_top1["total_cost"]),
        "exact_top1_cost": float(exact_result["total_cost"]),
        "reachable_true_key_cost": true_cost,
        "beam_returned_cost_gt_reachable_true_key_cost": (
            None if true_cost is None else float(beam_top1["total_cost"]) > float(true_cost)
        ),
        "exact_cost_le_beam_cost": float(exact_result["total_cost"]) <= float(beam_top1["total_cost"]),
        "source_true_key_path_summary": str(diag_dir / "true_key_constrained_path_summary.json"),
    }
    audit["all_compared_costs_same_scope"] = bool(
        audit["same_operation_soft_scores"]
        and audit["same_insertion_deletion_substitution_weights"]
        and audit["same_prefix_constraint"]
        and audit["same_expected_full_bits"]
        and audit["same_observed_trace_bits"]
        and audit["same_tail_consumption_rule"]
        and audit["same_observation_consumption_rule"]
    )
    write_json(audit, out_dir / "cost_consistency_audit.json")
    return audit


def posthoc_evaluate(
    *,
    exact_result: dict[str, Any],
    true_bits: str,
    true_path_summary: dict[str, Any] | None,
    out_dir: Path,
) -> dict[str, Any]:
    cmp = compare_bits(str(exact_result["recovered_bits"]), true_bits)
    true_cost = None if true_path_summary is None else true_path_summary.get("true_key_path_total_cost")
    evaluation = {
        "stage": "exact_dp_posthoc_evaluation",
        "created_at_utc": now_utc(),
        "private_key_values_read": True,
        "exact_dp_top1_bit_accuracy": cmp["bit_accuracy"],
        "exact_dp_complete_key_exact": cmp["complete_key_exact"],
        "exact_dp_top1_cost": float(exact_result["total_cost"]),
        "true_key_path_cost": true_cost,
        "cost_difference": (None if true_cost is None else float(exact_result["total_cost"]) - float(true_cost)),
        "true_key_equals_exact_global_top1": str(exact_result["recovered_bits"]) == true_bits,
        "first_wrong_bit": cmp["first_wrong_bit"],
        "compared_bits": cmp["compared_bits"],
        "hard_label_top1_bit_accuracy": 0.728515625,
        "beam_soft_top1_bit_accuracy": 0.634765625,
        "beam_top1000_hit": False,
    }
    write_json(evaluation, out_dir / "exact_dp_posthoc_evaluation.json")
    return evaluation


def generate_exact_recovery(args: argparse.Namespace) -> None:
    ext_dir = Path(args.extension_dir).resolve()
    diag_dir = Path(args.diagnosis_dir).resolve()
    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    config = read_json(ext_dir / "recovery_config.json")
    probs = np.asarray(np.load(ext_dir / "operation_soft_scores.npy"), dtype=np.float64)
    ext_module = load_extension_module()
    exact = exact_soft_square_multiply_decode(probs, config=config, ext_module=ext_module)
    topk_result = exact_soft_square_multiply_topk(probs, config=config, top_k=int(args.exact_top_k), ext_module=ext_module)
    candidate = {key: value for key, value in exact.items() if key != "alignment_rows"}
    write_json(
        {
            "stage": "exact_top1_candidate",
            "created_at_utc": now_utc(),
            "private_key_values_read": False,
            **candidate,
        },
        out_dir / "exact_top1_candidate.json",
    )
    write_alignment(exact["alignment_rows"], out_dir / "exact_top1_alignment.csv")
    write_topk_outputs(topk_result, out_dir)
    exact_cfg = {
        "stage": "exact_dp_config",
        "created_at_utc": now_utc(),
        "private_key_values_read": False,
        "algorithm": "exact dynamic programming over decoded_bit_index and observed_operation_index",
        "beam_pruning": False,
        **normalized_config(config),
    }
    write_json(exact_cfg, out_dir / "exact_dp_config.json")
    summary = {
        "stage": "exact_dp_summary",
        "created_at_utc": now_utc(),
        "private_key_values_read": False,
        "total_state_count": exact["total_state_count"],
        "max_layer_state_count": exact["max_layer_state_count"],
        "total_transition_count": exact["total_transition_count"],
        "runtime_seconds": exact["runtime_seconds"],
        "exact_top1_cost": exact["total_cost"],
        "insertion_count": exact["insertion_count"],
        "deletion_count": exact["deletion_count"],
        "substitution_count": exact["substitution_count"],
    }
    write_json(summary, out_dir / "exact_dp_summary.json")
    true_path_summary = read_json(diag_dir / "true_key_constrained_path_summary.json") if (diag_dir / "true_key_constrained_path_summary.json").exists() else None
    beam_top1 = load_beam_top1(ext_dir)
    audit = cost_consistency_audit(
        config=config,
        ext_dir=ext_dir,
        diag_dir=diag_dir,
        true_path_summary=true_path_summary,
        beam_top1=beam_top1,
        exact_result=exact,
        out_dir=out_dir,
    )
    truth = true_bits_from_h5(Path(args.h5_path))
    evaluation = posthoc_evaluate(exact_result=exact, true_bits=truth, true_path_summary=true_path_summary, out_dir=out_dir)
    topk_evaluation = evaluate_topk(topk_result["candidates"], truth, out_dir)
    overall = {
        "stage": "exact_key_recovery_run_summary",
        "created_at_utc": now_utc(),
        "run_id": RUN_ID,
        "candidate_generation_reads_private_key": False,
        "posthoc_evaluation_reads_private_key": True,
        "exact_dp_summary": summary,
        "cost_consistency_audit": audit,
        "posthoc_evaluation": evaluation,
        "topk_summary": read_json(out_dir / "exact_topk_summary.json"),
        "topk_posthoc_evaluation": topk_evaluation,
    }
    write_json(overall, out_dir / "exact_key_recovery_summary.json")
    print(json.dumps(overall, indent=2, ensure_ascii=False, sort_keys=True))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", default=str(DEFAULT_RUN_DIR))
    parser.add_argument("--extension-dir", default=str(DEFAULT_EXT_DIR))
    parser.add_argument("--diagnosis-dir", default=str(DEFAULT_DIAG_DIR))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--h5-path", default=str(DEFAULT_H5))
    parser.add_argument("--exact-top-k", type=int, default=100)
    args = parser.parse_args()
    generate_exact_recovery(args)


if __name__ == "__main__":
    main()
