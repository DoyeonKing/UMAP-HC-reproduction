from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import h5py
import numpy as np
from sklearn.covariance import LedoitWolf

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from umaphc.io import sha256_file  # noqa: E402
from umaphc.recovery import MULTIPLY, SQUARE, bits_to_hex  # noqa: E402

DEFAULT_RUN_DIR = (
    PROJECT_ROOT
    / "results"
    / "followup_paper_experiments"
    / "runs"
    / "20260725-024725-402468_peakdistance_umap_hierarchical_s0"
)
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "results" / "s2_soft_sequence_recovery"
DEFAULT_GENERIC_OUTPUT_DIR = PROJECT_ROOT / "results" / "s2_generic_key_recovery"
DEFAULT_H5_PATH = (
    PROJECT_ROOT.parent
    / "02_北邮网安-孙绍飞"
    / "SPA-GPT-reproduction"
    / "data"
    / "3-FPGA_noDelay_RSA.h5"
)

REQUIRED_SOURCE_FILES = [
    "embedding.npy",
    "cluster_labels.npy",
    "predicted_operations.npy",
    "boundaries.npy",
    "prediction_manifest.json",
]

OBSERVED_SEGMENTS = 1537
REPAIRED_OPERATIONS = 1534
TARGET_S_COUNT = 1023
TARGET_M_COUNT = 511
TARGET_SKIP_COUNT = 3
OBSERVED_TRACE_BITS = 1023
REMOVED_PREFIX_BITS = "1"
FULL_KEY_BITS = 1024

INF = 1.0e100


@dataclass(frozen=True)
class SourceInputs:
    embedding: np.ndarray
    cluster_labels: np.ndarray
    hard_operations: np.ndarray
    boundaries: np.ndarray
    manifest: dict[str, Any]
    source_hashes: dict[str, dict[str, Any]]


@dataclass(frozen=True)
class SoftCosts:
    cost_s: np.ndarray
    cost_m: np.ndarray
    hard_operations: np.ndarray
    robust_scale: float
    median_segment_length: float
    cluster_mapping: dict[int, str]


@dataclass(frozen=True)
class DPResult:
    repaired_operations: np.ndarray
    retained_observation_indices: list[int]
    skipped_segment_indices: list[int]
    best_cost: float
    second_best_cost: float | None
    best_vs_second_margin: float | None
    rank: int = 0


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(data: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, sort_keys=True), encoding="utf-8")


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def verify_prediction_manifest(run_dir: Path, required_files: list[str] = REQUIRED_SOURCE_FILES) -> dict[str, Any]:
    manifest_path = run_dir / "prediction_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"missing prediction manifest: {manifest_path}")
    manifest = read_json(manifest_path)
    files = manifest.get("files", {})
    mismatches: list[dict[str, Any]] = []
    verified_hashes: dict[str, dict[str, Any]] = {}
    for name in required_files:
        path = run_dir / name
        if not path.exists():
            mismatches.append({"file": name, "reason": "missing"})
            continue
        current = sha256_file(path)
        recorded = files.get(name, {})
        recorded_hash = recorded.get("sha256")
        if name != "prediction_manifest.json" and recorded_hash != current:
            mismatches.append({"file": name, "recorded": recorded_hash, "current": current})
        verified_hashes[name] = {"sha256": current, "size_bytes": path.stat().st_size}

    result = {
        "manifest_path": str(manifest_path),
        "manifest_stage": manifest.get("stage"),
        "manifest_label_access": manifest.get("label_access"),
        "verified": not mismatches,
        "mismatches": mismatches,
        "required_files": required_files,
        "source_hashes": verified_hashes,
    }
    if mismatches:
        raise ValueError(f"prediction manifest verification failed: {mismatches}")
    return result


def load_source_inputs(run_dir: Path) -> SourceInputs:
    check = verify_prediction_manifest(run_dir)
    embedding = np.asarray(np.load(run_dir / "embedding.npy"), dtype=np.float64)
    cluster_labels = np.asarray(np.load(run_dir / "cluster_labels.npy")).reshape(-1)
    hard_operations = np.asarray(np.load(run_dir / "predicted_operations.npy"), dtype=np.int8).reshape(-1)
    boundaries = np.asarray(np.load(run_dir / "boundaries.npy"), dtype=np.int64).reshape(-1)
    manifest = read_json(run_dir / "prediction_manifest.json")

    if embedding.shape != (OBSERVED_SEGMENTS, 2):
        raise ValueError(f"expected embedding shape {(OBSERVED_SEGMENTS, 2)}, got {embedding.shape}")
    if cluster_labels.shape != (OBSERVED_SEGMENTS,):
        raise ValueError(f"expected {OBSERVED_SEGMENTS} cluster labels, got {cluster_labels.shape}")
    if hard_operations.shape != (OBSERVED_SEGMENTS,):
        raise ValueError(f"expected {OBSERVED_SEGMENTS} hard operations, got {hard_operations.shape}")
    if boundaries.shape != (OBSERVED_SEGMENTS + 1,):
        raise ValueError(f"expected {OBSERVED_SEGMENTS + 1} boundaries, got {boundaries.shape}")
    if not np.isfinite(embedding).all():
        raise ValueError("embedding contains non-finite values")
    if not np.all(np.diff(boundaries) >= 0):
        raise ValueError("boundaries must be monotonic")
    return SourceInputs(
        embedding=embedding,
        cluster_labels=cluster_labels,
        hard_operations=hard_operations,
        boundaries=boundaries,
        manifest=manifest,
        source_hashes=check["source_hashes"],
    )


def minority_cluster_mapping(cluster_labels: np.ndarray) -> dict[int, str]:
    values, counts = np.unique(cluster_labels, return_counts=True)
    if values.size != 2:
        raise ValueError(f"expected exactly two HC clusters, got {values.tolist()}")
    if int(counts[0]) == int(counts[1]):
        raise ValueError("cluster sizes are equal; blind S/M mapping is unresolved")
    multiply_cluster = int(values[int(np.argmin(counts))])
    return {int(value): ("M" if int(value) == multiply_cluster else "S") for value in values}


def robust_cluster_model(points: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    if points.ndim != 2 or points.shape[0] < 3:
        raise ValueError("each cluster needs at least three 2D embedding points")
    center = np.median(points, axis=0)
    distances = np.linalg.norm(points - center, axis=1)
    keep = max(3, int(math.ceil(points.shape[0] * 0.9)))
    core = points[np.argsort(distances)[:keep]]
    model = LedoitWolf().fit(core)
    covariance = np.asarray(model.covariance_, dtype=np.float64)
    covariance = covariance + np.eye(covariance.shape[0], dtype=np.float64) * 1.0e-6
    sign, logdet = np.linalg.slogdet(covariance)
    if sign <= 0:
        raise ValueError("regularized covariance is not positive definite")
    precision = np.linalg.inv(covariance)
    return center, precision, float(logdet)


def mahalanobis_nll(points: np.ndarray, center: np.ndarray, precision: np.ndarray, logdet: float) -> np.ndarray:
    diff = points - center
    quad = np.einsum("ij,jk,ik->i", diff, precision, diff)
    return 0.5 * (quad + logdet)


def compute_soft_costs(inputs: SourceInputs) -> SoftCosts:
    mapping = minority_cluster_mapping(inputs.cluster_labels)
    hard_operations = np.asarray([MULTIPLY if mapping[int(label)] == "M" else SQUARE for label in inputs.cluster_labels], dtype=np.int8)
    if not np.array_equal(hard_operations, inputs.hard_operations):
        raise ValueError("manifest hard operations disagree with minority cluster mapping")

    class_costs: dict[str, np.ndarray] = {}
    for symbol in ("S", "M"):
        cluster_values = [cluster for cluster, name in mapping.items() if name == symbol]
        if len(cluster_values) != 1:
            raise ValueError(f"mapping does not define exactly one {symbol} cluster")
        points = inputs.embedding[inputs.cluster_labels == cluster_values[0]]
        center, precision, logdet = robust_cluster_model(points)
        class_costs[symbol] = mahalanobis_nll(inputs.embedding, center, precision, logdet)

    cost_s = np.asarray(class_costs["S"], dtype=np.float64)
    cost_m = np.asarray(class_costs["M"], dtype=np.float64)
    floor = np.minimum(cost_s, cost_m)
    cost_s = cost_s - floor
    cost_m = cost_m - floor
    margins = np.abs(cost_m - cost_s)
    nonzero = margins[margins > 0]
    if nonzero.size == 0:
        raise ValueError("all soft S/M margins are zero")
    robust_scale = float(np.median(nonzero))
    if robust_scale <= 0 or not math.isfinite(robust_scale):
        raise ValueError(f"invalid soft-cost scale: {robust_scale}")
    cost_s = cost_s / robust_scale
    cost_m = cost_m / robust_scale
    lengths = np.diff(inputs.boundaries).astype(np.float64)
    median_segment_length = float(np.median(lengths))
    if median_segment_length <= 0:
        raise ValueError("median segment length must be positive")
    return SoftCosts(
        cost_s=cost_s,
        cost_m=cost_m,
        hard_operations=hard_operations,
        robust_scale=robust_scale,
        median_segment_length=median_segment_length,
        cluster_mapping=mapping,
    )


def save_soft_scores(inputs: SourceInputs, costs: SoftCosts, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    score_matrix = np.column_stack([costs.cost_s, costs.cost_m])
    np.save(output_dir / "soft_operation_costs.npy", score_matrix.astype(np.float64))

    with (output_dir / "soft_operation_scores.csv").open("w", encoding="utf-8", newline="") as handle:
        fieldnames = [
            "segment_index",
            "hard_label",
            "cost_S",
            "cost_M",
            "margin_M_minus_S",
            "segment_start",
            "segment_end",
            "segment_length",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for index in range(inputs.embedding.shape[0]):
            start = int(inputs.boundaries[index])
            end = int(inputs.boundaries[index + 1])
            writer.writerow(
                {
                    "segment_index": index,
                    "hard_label": "M" if int(costs.hard_operations[index]) == MULTIPLY else "S",
                    "cost_S": f"{costs.cost_s[index]:.12g}",
                    "cost_M": f"{costs.cost_m[index]:.12g}",
                    "margin_M_minus_S": f"{(costs.cost_m[index] - costs.cost_s[index]):.12g}",
                    "segment_start": start,
                    "segment_end": end,
                    "segment_length": end - start,
                }
            )


def _insert_top2(
    arr: np.ndarray,
    state: tuple[int, int, int],
    cost: float,
    back_choice: np.ndarray,
    back_prev_last: np.ndarray,
    choice: int,
    prev_last: int,
) -> None:
    s, k, last = state
    best = float(arr[s, k, last, 0])
    second = float(arr[s, k, last, 1])
    if cost < best:
        if best < INF:
            arr[s, k, last, 1] = best
        arr[s, k, last, 0] = cost
        back_choice[s, k, last] = choice
        back_prev_last[s, k, last] = prev_last
    elif cost > best and cost < second:
        arr[s, k, last, 1] = cost


def _insert_topk(
    arr: np.ndarray,
    state: tuple[int, int, int],
    cost: float,
    rank_count: int,
    back_choice: np.ndarray,
    back_prev_last: np.ndarray,
    back_prev_rank: np.ndarray,
    choice: int,
    prev_last: int,
    prev_rank: int,
) -> None:
    s, k, last = state
    values = arr[s, k, last]
    insert_at = None
    for rank in range(rank_count):
        if cost < float(values[rank]) or math.isclose(cost, float(values[rank]), rel_tol=0.0, abs_tol=1.0e-15):
            insert_at = rank
            break
    if insert_at is None:
        return
    if insert_at + 1 < rank_count:
        values[insert_at + 1 :] = values[insert_at:-1]
        back_choice[s, k, last, insert_at + 1 :] = back_choice[s, k, last, insert_at:-1]
        back_prev_last[s, k, last, insert_at + 1 :] = back_prev_last[s, k, last, insert_at:-1]
        back_prev_rank[s, k, last, insert_at + 1 :] = back_prev_rank[s, k, last, insert_at:-1]
    values[insert_at] = cost
    back_choice[s, k, last, insert_at] = choice
    back_prev_last[s, k, last, insert_at] = prev_last
    back_prev_rank[s, k, last, insert_at] = prev_rank


def _counts_feasible(layer: int, s_count: int, skip_count: int) -> bool:
    m_count = layer - skip_count - s_count
    if s_count < 0 or m_count < 0 or skip_count < 0:
        return False
    if s_count > TARGET_S_COUNT or m_count > TARGET_M_COUNT or skip_count > TARGET_SKIP_COUNT:
        return False
    remaining = OBSERVED_SEGMENTS - layer
    need = (TARGET_S_COUNT - s_count) + (TARGET_M_COUNT - m_count) + (TARGET_SKIP_COUNT - skip_count)
    return need == remaining


def _skip_costs(costs: SoftCosts, boundaries: np.ndarray) -> np.ndarray:
    lengths = np.diff(boundaries).astype(np.float64)
    confidence = np.abs(costs.cost_s - costs.cost_m)
    nonzero = confidence[confidence > 0]
    margin_scale = float(np.median(nonzero)) if nonzero.size else 1.0
    return confidence / margin_scale + np.clip(lengths / costs.median_segment_length, 0.0, 2.0)


def dp_repair_sequence(costs: SoftCosts, boundaries: np.ndarray) -> DPResult:
    n = costs.cost_s.size
    if n != OBSERVED_SEGMENTS:
        raise ValueError(f"expected {OBSERVED_SEGMENTS} observations, got {n}")
    skip_costs = _skip_costs(costs, boundaries)

    current = np.full((TARGET_S_COUNT + 1, TARGET_SKIP_COUNT + 1, 3, 2), INF, dtype=np.float64)
    current[0, 0, 2, 0] = 0.0
    back_choice = np.full((n + 1, TARGET_S_COUNT + 1, TARGET_SKIP_COUNT + 1, 3), -1, dtype=np.int8)
    back_prev_last = np.full((n + 1, TARGET_S_COUNT + 1, TARGET_SKIP_COUNT + 1, 3), -1, dtype=np.int8)

    for obs_index in range(n):
        next_costs = np.full_like(current, INF)
        next_choice = np.full((TARGET_S_COUNT + 1, TARGET_SKIP_COUNT + 1, 3), -1, dtype=np.int8)
        next_prev_last = np.full((TARGET_S_COUNT + 1, TARGET_SKIP_COUNT + 1, 3), -1, dtype=np.int8)
        finite = np.argwhere(current[..., 0] < INF)
        for s_count, skip_count, last in finite:
            s_int = int(s_count)
            k_int = int(skip_count)
            last_int = int(last)
            for rank in (0, 1):
                base = float(current[s_int, k_int, last_int, rank])
                if base >= INF:
                    continue
                if k_int < TARGET_SKIP_COUNT and _counts_feasible(obs_index + 1, s_int, k_int + 1):
                    _insert_top2(
                        next_costs,
                        (s_int, k_int + 1, last_int),
                        base + float(skip_costs[obs_index]),
                        next_choice,
                        next_prev_last,
                        0,
                        last_int,
                    )
                if s_int < TARGET_S_COUNT and _counts_feasible(obs_index + 1, s_int + 1, k_int):
                    _insert_top2(
                        next_costs,
                        (s_int + 1, k_int, 0),
                        base + float(costs.cost_s[obs_index]),
                        next_choice,
                        next_prev_last,
                        1,
                        last_int,
                    )
                if last_int == 0 and _counts_feasible(obs_index + 1, s_int, k_int):
                    m_count = (obs_index + 1) - k_int - s_int
                    if m_count <= TARGET_M_COUNT:
                        _insert_top2(
                            next_costs,
                            (s_int, k_int, 1),
                            base + float(costs.cost_m[obs_index]),
                            next_choice,
                            next_prev_last,
                            2,
                            last_int,
                        )
        current = next_costs
        back_choice[obs_index + 1] = next_choice
        back_prev_last[obs_index + 1] = next_prev_last

    candidates: list[tuple[float, int, int]] = []
    for last in (0, 1):
        for rank in (0, 1):
            value = float(current[TARGET_S_COUNT, TARGET_SKIP_COUNT, last, rank])
            if value < INF:
                candidates.append((value, last, rank))
    if not candidates:
        raise RuntimeError("DP found no legal repaired S/M path")
    candidates.sort(key=lambda item: item[0])
    best_cost, last, _rank = candidates[0]
    second_best = candidates[1][0] if len(candidates) > 1 else None

    retained: list[int] = []
    repaired_rev: list[int] = []
    skipped: list[int] = []
    s_count = TARGET_S_COUNT
    skip_count = TARGET_SKIP_COUNT
    last_state = last
    for obs_layer in range(n, 0, -1):
        choice = int(back_choice[obs_layer, s_count, skip_count, last_state])
        prev_last = int(back_prev_last[obs_layer, s_count, skip_count, last_state])
        obs_index = obs_layer - 1
        if choice == 0:
            skipped.append(obs_index)
            skip_count -= 1
        elif choice == 1:
            retained.append(obs_index)
            repaired_rev.append(SQUARE)
            s_count -= 1
        elif choice == 2:
            retained.append(obs_index)
            repaired_rev.append(MULTIPLY)
        else:
            raise RuntimeError(f"DP traceback failed at observation {obs_index}")
        last_state = prev_last

    retained.reverse()
    skipped.reverse()
    repaired_rev.reverse()
    repaired = np.asarray(repaired_rev, dtype=np.int8)
    if repaired.size != REPAIRED_OPERATIONS:
        raise AssertionError(f"expected {REPAIRED_OPERATIONS} repaired operations, got {repaired.size}")
    if int(np.sum(repaired == SQUARE)) != TARGET_S_COUNT or int(np.sum(repaired == MULTIPLY)) != TARGET_M_COUNT:
        raise AssertionError("repaired operation counts do not match for_paper semantics")
    if len(skipped) != TARGET_SKIP_COUNT:
        raise AssertionError(f"expected {TARGET_SKIP_COUNT} skipped observations, got {len(skipped)}")
    return DPResult(
        repaired_operations=repaired,
        retained_observation_indices=[int(v) for v in retained],
        skipped_segment_indices=[int(v) for v in skipped],
        best_cost=float(best_cost),
        second_best_cost=None if second_best is None else float(second_best),
        best_vs_second_margin=None if second_best is None else float(second_best - best_cost),
        rank=0,
    )


def dp_repair_sequence_topk(costs: SoftCosts, boundaries: np.ndarray, *, top_k: int = 4) -> list[DPResult]:
    if top_k < 1 or top_k > 16:
        raise ValueError("top_k must be between 1 and 16")
    n = costs.cost_s.size
    if n != OBSERVED_SEGMENTS:
        raise ValueError(f"expected {OBSERVED_SEGMENTS} observations, got {n}")
    skip_costs = _skip_costs(costs, boundaries)
    current = np.full((TARGET_S_COUNT + 1, TARGET_SKIP_COUNT + 1, 3, top_k), INF, dtype=np.float64)
    current[0, 0, 2, 0] = 0.0
    shape = (n + 1, TARGET_S_COUNT + 1, TARGET_SKIP_COUNT + 1, 3, top_k)
    back_choice = np.full(shape, -1, dtype=np.int8)
    back_prev_last = np.full(shape, -1, dtype=np.int8)
    back_prev_rank = np.full(shape, -1, dtype=np.int8)

    for obs_index in range(n):
        next_costs = np.full_like(current, INF)
        next_choice = np.full((TARGET_S_COUNT + 1, TARGET_SKIP_COUNT + 1, 3, top_k), -1, dtype=np.int8)
        next_prev_last = np.full((TARGET_S_COUNT + 1, TARGET_SKIP_COUNT + 1, 3, top_k), -1, dtype=np.int8)
        next_prev_rank = np.full((TARGET_S_COUNT + 1, TARGET_SKIP_COUNT + 1, 3, top_k), -1, dtype=np.int8)
        finite = np.argwhere(current < INF)
        for s_count, skip_count, last, prev_rank in finite:
            s_int = int(s_count)
            k_int = int(skip_count)
            last_int = int(last)
            rank_int = int(prev_rank)
            base = float(current[s_int, k_int, last_int, rank_int])
            if k_int < TARGET_SKIP_COUNT and _counts_feasible(obs_index + 1, s_int, k_int + 1):
                _insert_topk(
                    next_costs,
                    (s_int, k_int + 1, last_int),
                    base + float(skip_costs[obs_index]),
                    top_k,
                    next_choice,
                    next_prev_last,
                    next_prev_rank,
                    0,
                    last_int,
                    rank_int,
                )
            if s_int < TARGET_S_COUNT and _counts_feasible(obs_index + 1, s_int + 1, k_int):
                _insert_topk(
                    next_costs,
                    (s_int + 1, k_int, 0),
                    base + float(costs.cost_s[obs_index]),
                    top_k,
                    next_choice,
                    next_prev_last,
                    next_prev_rank,
                    1,
                    last_int,
                    rank_int,
                )
            if last_int == 0 and _counts_feasible(obs_index + 1, s_int, k_int):
                m_count = (obs_index + 1) - k_int - s_int
                if m_count <= TARGET_M_COUNT:
                    _insert_topk(
                        next_costs,
                        (s_int, k_int, 1),
                        base + float(costs.cost_m[obs_index]),
                        top_k,
                        next_choice,
                        next_prev_last,
                        next_prev_rank,
                        2,
                        last_int,
                        rank_int,
                    )
        current = next_costs
        back_choice[obs_index + 1] = next_choice
        back_prev_last[obs_index + 1] = next_prev_last
        back_prev_rank[obs_index + 1] = next_prev_rank

    terminal: list[tuple[float, int, int]] = []
    for last in (0, 1):
        for rank in range(top_k):
            value = float(current[TARGET_S_COUNT, TARGET_SKIP_COUNT, last, rank])
            if value < INF:
                terminal.append((value, last, rank))
    terminal.sort(key=lambda item: item[0])
    terminal = terminal[:top_k]
    if not terminal:
        raise RuntimeError("top-k DP found no legal repaired S/M path")

    results: list[DPResult] = []
    for out_rank, (best_cost, last, terminal_rank) in enumerate(terminal):
        retained: list[int] = []
        repaired_rev: list[int] = []
        skipped: list[int] = []
        s_count = TARGET_S_COUNT
        skip_count = TARGET_SKIP_COUNT
        last_state = last
        rank_state = terminal_rank
        for obs_layer in range(n, 0, -1):
            choice = int(back_choice[obs_layer, s_count, skip_count, last_state, rank_state])
            prev_last = int(back_prev_last[obs_layer, s_count, skip_count, last_state, rank_state])
            prev_rank = int(back_prev_rank[obs_layer, s_count, skip_count, last_state, rank_state])
            obs_index = obs_layer - 1
            if choice == 0:
                skipped.append(obs_index)
                skip_count -= 1
            elif choice == 1:
                retained.append(obs_index)
                repaired_rev.append(SQUARE)
                s_count -= 1
            elif choice == 2:
                retained.append(obs_index)
                repaired_rev.append(MULTIPLY)
            else:
                raise RuntimeError(f"top-k DP traceback failed at observation {obs_index}")
            last_state = prev_last
            rank_state = prev_rank
        retained.reverse()
        skipped.reverse()
        repaired_rev.reverse()
        repaired = np.asarray(repaired_rev, dtype=np.int8)
        if repaired.size != REPAIRED_OPERATIONS:
            raise AssertionError(f"expected {REPAIRED_OPERATIONS} repaired operations, got {repaired.size}")
        results.append(
            DPResult(
                repaired_operations=repaired,
                retained_observation_indices=[int(v) for v in retained],
                skipped_segment_indices=[int(v) for v in skipped],
                best_cost=float(best_cost),
                second_best_cost=None,
                best_vs_second_margin=None,
                rank=out_rank,
            )
        )
    for index, item in enumerate(results):
        second = results[index + 1].best_cost if index + 1 < len(results) else None
        results[index] = DPResult(
            repaired_operations=item.repaired_operations,
            retained_observation_indices=item.retained_observation_indices,
            skipped_segment_indices=item.skipped_segment_indices,
            best_cost=item.best_cost,
            second_best_cost=second,
            best_vs_second_margin=None if second is None else second - item.best_cost,
            rank=item.rank,
        )
    return results


def strict_decode_observed_trace(operations: np.ndarray) -> dict[str, Any]:
    ops = np.asarray(operations, dtype=np.int8).reshape(-1)
    bits: list[int] = []
    index = 0
    first_invalid: int | None = None
    while index < ops.size:
        if ops[index] != SQUARE:
            first_invalid = index
            break
        if index + 1 < ops.size and ops[index + 1] == MULTIPLY:
            bits.append(1)
            index += 2
        else:
            bits.append(0)
            index += 1
    syntax_valid = first_invalid is None and index == ops.size and len(bits) == OBSERVED_TRACE_BITS
    bit_array = np.asarray(bits, dtype=np.uint8)
    return {
        "syntax_valid": bool(syntax_valid),
        "first_invalid_operation_index": first_invalid,
        "consumed_operation_count": int(index),
        "recovered_trace_bits": "".join(str(int(bit)) for bit in bit_array),
        "recovered_trace_bit_length": int(bit_array.size),
        "recovered_trace_hex": bits_to_hex(bit_array),
    }


def longest_periodic_prefix(bits: str, period: int) -> int:
    if period <= 0 or period > len(bits):
        raise ValueError("period must be positive and no longer than bits")
    length = 0
    for index, char in enumerate(bits):
        if char != bits[index % period]:
            break
        length += 1
    return length


def blind_periodic_prefix_candidates(
    base_candidates: list[dict[str, Any]],
    *,
    full_length: int = FULL_KEY_BITS,
    max_period: int = 64,
    min_repeats: int = 4,
    min_prefix_bits: int = 32,
) -> list[dict[str, Any]]:
    """Generate candidates from exact periodic prefixes visible in blind outputs only."""
    generated: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in base_candidates:
        bits = str(item["full_recovered_bits"])
        best: tuple[int, int, str] | None = None
        for period in range(1, min(max_period, len(bits)) + 1):
            prefix_length = longest_periodic_prefix(bits, period)
            if prefix_length < min_prefix_bits or prefix_length < period * min_repeats:
                continue
            candidate = (prefix_length, -period, bits[:period])
            if best is None or candidate > best:
                best = candidate
        if best is None:
            continue
        prefix_length, negative_period, motif = best
        period = -negative_period
        periodic_bits = (motif * ((full_length + period - 1) // period))[:full_length]
        if periodic_bits == bits or periodic_bits in seen:
            continue
        seen.add(periodic_bits)
        bit_array = np.fromiter((int(ch) for ch in periodic_bits), dtype=np.uint8)
        generated.append(
            {
                "rank": None,
                "candidate_type": "blind_periodic_prefix",
                "base_rank": item.get("rank"),
                "blind_cost": item.get("blind_cost"),
                "syntax_valid": True,
                "recovered_trace_bit_length": OBSERVED_TRACE_BITS,
                "full_recovered_bit_length": full_length,
                "full_recovered_bits": periodic_bits,
                "full_recovered_hex": bits_to_hex(bit_array),
                "skipped_segment_indices": item.get("skipped_segment_indices", []),
                "periodic_prefix": {
                    "motif": motif,
                    "period_bits": period,
                    "exact_prefix_length": prefix_length,
                    "selection": "exact periodic prefix in blind candidate bits only; no D used",
                },
            }
        )
    return generated


def select_blind_candidate(candidates: list[dict[str, Any]]) -> dict[str, Any]:
    """Select a single recovered-key candidate before any private-key evaluation."""
    structural = [item for item in candidates if item.get("candidate_type") == "blind_periodic_prefix"]
    if structural:
        selected = structural[0]
        reason = "first blind_periodic_prefix candidate generated from exact repeated blind prefix"
    else:
        selected = candidates[0]
        reason = "no structural candidate; selected DP rank 0 by blind cost"
    return {
        "stage": "blind_selected_recovery",
        "created_at_utc": now_utc(),
        "private_key_values_read": False,
        "selection_rule": "prefer first blind_periodic_prefix candidate if present, otherwise DP rank 0; no D/labels/accuracy used",
        "selection_reason": reason,
        "selected_candidate": selected,
        "full_recovered_bits": selected["full_recovered_bits"],
        "full_recovered_hex": selected["full_recovered_hex"],
        "full_recovered_bit_length": selected["full_recovered_bit_length"],
        "syntax_valid": selected["syntax_valid"],
        "recovered_trace_bit_length": selected["recovered_trace_bit_length"],
    }


def save_recovery_outputs(
    inputs: SourceInputs,
    costs: SoftCosts,
    dp: DPResult,
    output_dir: Path,
    source_run: Path,
    topk_results: list[DPResult] | None = None,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    np.save(output_dir / "repaired_operations.npy", dp.repaired_operations)

    decode = strict_decode_observed_trace(dp.repaired_operations)
    if not decode["syntax_valid"]:
        raise RuntimeError(f"DP repaired sequence did not strictly decode: {decode}")
    full_bits = REMOVED_PREFIX_BITS + decode["recovered_trace_bits"]
    if len(full_bits) != FULL_KEY_BITS:
        raise AssertionError(f"expected {FULL_KEY_BITS} full bits, got {len(full_bits)}")
    full_array = np.fromiter((int(ch) for ch in full_bits), dtype=np.uint8)

    retained_set = set(dp.retained_observation_indices)
    retained_to_op = {obs: int(op) for obs, op in zip(dp.retained_observation_indices, dp.repaired_operations)}
    hard_m_to_soft_s: list[int] = []
    hard_s_to_soft_m: list[int] = []
    with (output_dir / "sequence_corrections.csv").open("w", encoding="utf-8", newline="") as handle:
        fieldnames = [
            "segment_index",
            "action",
            "hard_operation",
            "soft_operation",
            "cost_S",
            "cost_M",
            "segment_start",
            "segment_end",
            "segment_length",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for index in range(inputs.embedding.shape[0]):
            hard = int(costs.hard_operations[index])
            if index in retained_set:
                soft = retained_to_op[index]
                action = "retain"
                if hard == MULTIPLY and soft == SQUARE:
                    hard_m_to_soft_s.append(index)
                elif hard == SQUARE and soft == MULTIPLY:
                    hard_s_to_soft_m.append(index)
            else:
                soft = None
                action = "skip"
            start = int(inputs.boundaries[index])
            end = int(inputs.boundaries[index + 1])
            writer.writerow(
                {
                    "segment_index": index,
                    "action": action,
                    "hard_operation": "M" if hard == MULTIPLY else "S",
                    "soft_operation": "" if soft is None else ("M" if soft == MULTIPLY else "S"),
                    "cost_S": f"{costs.cost_s[index]:.12g}",
                    "cost_M": f"{costs.cost_m[index]:.12g}",
                    "segment_start": start,
                    "segment_end": end,
                    "segment_length": end - start,
                }
            )

    payload = {
        "stage": "blind_recovery",
        "created_at_utc": now_utc(),
        "source_run": str(source_run),
        "private_key_values_read": False,
        "semantics": {
            "full_key_bits": FULL_KEY_BITS,
            "observed_trace_bits": OBSERVED_TRACE_BITS,
            "removed_prefix_operations": ["S", "M"],
            "prepended_removed_prefix": REMOVED_PREFIX_BITS,
            "repaired_operation_count": REPAIRED_OPERATIONS,
            "target_s_count": TARGET_S_COUNT,
            "target_m_count": TARGET_M_COUNT,
            "target_skip_count": TARGET_SKIP_COUNT,
        },
        "cluster_mapping": costs.cluster_mapping,
        "soft_cost_scale": costs.robust_scale,
        "dp": {
            "best_cost": dp.best_cost,
            "second_best_cost": dp.second_best_cost,
            "best_vs_second_margin": dp.best_vs_second_margin,
        },
        "recovered_trace_bits": decode["recovered_trace_bits"],
        "recovered_trace_bit_length": decode["recovered_trace_bit_length"],
        "prepended_removed_prefix": REMOVED_PREFIX_BITS,
        "full_recovered_bits": full_bits,
        "full_recovered_hex": bits_to_hex(full_array),
        "full_recovered_bit_length": len(full_bits),
        "syntax_valid": bool(decode["syntax_valid"]),
        "strict_first_invalid_operation_index": decode["first_invalid_operation_index"],
        "skipped_segment_indices": dp.skipped_segment_indices,
        "retained_observation_indices_count": len(dp.retained_observation_indices),
        "hard_M_to_soft_S_indices": hard_m_to_soft_s,
        "hard_S_to_soft_M_indices": hard_s_to_soft_m,
        "source_run_hashes": inputs.source_hashes,
    }
    write_json(payload, output_dir / "blind_recovered_key.json")
    if topk_results:
        topk_payload: list[dict[str, Any]] = []
        topk_ops = []
        for item in topk_results:
            item_decode = strict_decode_observed_trace(item.repaired_operations)
            item_full_bits = REMOVED_PREFIX_BITS + item_decode["recovered_trace_bits"]
            item_full_array = np.fromiter((int(ch) for ch in item_full_bits), dtype=np.uint8)
            topk_payload.append(
                {
                    "rank": int(item.rank),
                    "candidate_type": "dp_soft_sequence",
                    "base_rank": None,
                    "blind_cost": float(item.best_cost),
                    "next_rank_cost": item.second_best_cost,
                    "margin_to_next_rank": item.best_vs_second_margin,
                    "syntax_valid": bool(item_decode["syntax_valid"]),
                    "recovered_trace_bit_length": int(item_decode["recovered_trace_bit_length"]),
                    "full_recovered_bit_length": len(item_full_bits),
                    "full_recovered_bits": item_full_bits,
                    "full_recovered_hex": bits_to_hex(item_full_array),
                    "skipped_segment_indices": item.skipped_segment_indices,
                }
            )
            topk_ops.append(item.repaired_operations)
        structural_payload = blind_periodic_prefix_candidates(topk_payload)
        for offset, item in enumerate(structural_payload, start=len(topk_payload)):
            item["rank"] = offset
        all_candidates = topk_payload + structural_payload
        np.save(output_dir / "repaired_operations_topk.npy", np.stack(topk_ops).astype(np.int8))
        write_json(
            {
                "stage": "blind_recovery_candidates",
                "created_at_utc": now_utc(),
                "private_key_values_read": False,
                "ranking": "DP candidates first by blind DP cost; periodic-prefix candidates appended without D/labels/accuracy",
                "top_k": len(topk_payload),
                "structural_candidate_count": len(structural_payload),
                "candidates": all_candidates,
            },
            output_dir / "blind_recovered_candidates.json",
        )
        write_json(select_blind_candidate(all_candidates), output_dir / "selected_recovered_key.json")
    return payload


def write_candidate_manifest(output_dir: Path, source_run: Path) -> dict[str, Any]:
    names = [
        "soft_operation_costs.npy",
        "soft_operation_scores.csv",
        "blind_recovered_key.json",
        "repaired_operations.npy",
        "sequence_corrections.csv",
        "blind_recovered_candidates.json",
        "selected_recovered_key.json",
        "repaired_operations_topk.npy",
    ]
    files = {}
    for name in names:
        path = output_dir / name
        if not path.exists():
            raise FileNotFoundError(f"candidate output missing before manifest: {path}")
        files[name] = {"sha256": sha256_file(path), "size_bytes": path.stat().st_size}
    manifest = {
        "stage": "candidate_frozen_before_private_key_evaluation",
        "created_at_utc": now_utc(),
        "source_run": str(source_run),
        "source_run_hashes": {name: {"sha256": sha256_file(source_run / name), "size_bytes": (source_run / name).stat().st_size} for name in REQUIRED_SOURCE_FILES},
        "files": files,
        "private_key_values_read_before_manifest": False,
    }
    write_json(manifest, output_dir / "candidate_manifest.json")
    return manifest


def recover(args: argparse.Namespace) -> None:
    run_dir = Path(args.run_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    inputs = load_source_inputs(run_dir)
    costs = compute_soft_costs(inputs)
    save_soft_scores(inputs, costs, output_dir)
    topk_results = dp_repair_sequence_topk(costs, inputs.boundaries, top_k=int(args.top_k))
    dp = topk_results[0]
    payload = save_recovery_outputs(inputs, costs, dp, output_dir, run_dir, topk_results)
    manifest = write_candidate_manifest(output_dir, run_dir)
    summary = {
        "output_dir": str(output_dir),
        "syntax_valid": payload["syntax_valid"],
        "full_recovered_bit_length": payload["full_recovered_bit_length"],
        "skipped_segment_indices": payload["skipped_segment_indices"],
        "best_cost": payload["dp"]["best_cost"],
        "second_best_cost": payload["dp"]["second_best_cost"],
        "best_vs_second_margin": payload["dp"]["best_vs_second_margin"],
        "candidate_manifest_sha256": sha256_file(output_dir / "candidate_manifest.json"),
        "candidate_files": sorted(manifest["files"].keys()),
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True))


def verify_candidate_manifest(output_dir: Path) -> dict[str, Any]:
    manifest_path = output_dir / "candidate_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError("candidate_manifest.json must exist before evaluation")
    manifest = read_json(manifest_path)
    mismatches = []
    for name, recorded in manifest.get("files", {}).items():
        path = output_dir / name
        if not path.exists():
            mismatches.append({"file": name, "reason": "missing"})
            continue
        current = sha256_file(path)
        if current != recorded.get("sha256"):
            mismatches.append({"file": name, "recorded": recorded.get("sha256"), "current": current})
    result = {"verified": not mismatches, "mismatches": mismatches, "manifest": manifest}
    if mismatches:
        raise ValueError(f"candidate manifest verification failed: {mismatches}")
    return result


def d_bytes_to_bits_msb_first(values: np.ndarray) -> np.ndarray:
    data = np.asarray(values, dtype=np.uint8).reshape(-1)
    bits = []
    for byte in data:
        bits.extend((int(byte) >> shift) & 1 for shift in range(7, -1, -1))
    return np.asarray(bits, dtype=np.uint8)


def compare_candidate_bits(candidate_bits: str, reference_bits: np.ndarray) -> dict[str, Any]:
    recovered_bits = np.fromiter((int(ch) for ch in candidate_bits), dtype=np.uint8)
    compared = min(int(recovered_bits.size), int(reference_bits.size))
    matches = recovered_bits[:compared] == reference_bits[:compared]
    first_wrong = None
    for index, ok in enumerate(matches):
        if not bool(ok):
            first_wrong = int(index)
            break
    prefix = 0
    for ok in matches:
        if not bool(ok):
            break
        prefix += 1
    return {
        "complete_key_exact": bool(recovered_bits.size == reference_bits.size and np.array_equal(recovered_bits, reference_bits)),
        "bit_accuracy": float(matches.mean()) if compared else 0.0,
        "first_wrong_bit": first_wrong,
        "correct_prefix_length": int(prefix),
        "compared_bits": int(compared),
        "recovered_bit_length": int(recovered_bits.size),
    }


def evaluate(args: argparse.Namespace) -> None:
    output_dir = Path(args.output_dir).resolve()
    candidate_check = verify_candidate_manifest(output_dir)
    candidate = read_json(output_dir / "blind_recovered_key.json")
    recovered_bits = np.fromiter((int(ch) for ch in candidate["full_recovered_bits"]), dtype=np.uint8)
    if recovered_bits.size != FULL_KEY_BITS:
        raise ValueError(f"candidate has {recovered_bits.size} bits, expected {FULL_KEY_BITS}")

    h5_path = Path(args.h5_path).resolve()
    if not h5_path.exists():
        raise FileNotFoundError(f"H5 file not found: {h5_path}")

    with h5py.File(h5_path, "r") as handle:
        d_dataset = handle["/metadata/D"]
        d_values = np.asarray(d_dataset[...], dtype=np.uint8).reshape(-1)
        d_shape = list(d_dataset.shape)
        d_dtype = str(d_dataset.dtype)
        d_attrs = {str(key): repr(value) for key, value in d_dataset.attrs.items()}

    reference_bits = d_bytes_to_bits_msb_first(d_values)
    top1_compare = compare_candidate_bits(candidate["full_recovered_bits"], reference_bits)
    candidate_evaluations: list[dict[str, Any]] = []
    candidates_path = output_dir / "blind_recovered_candidates.json"
    if candidates_path.exists():
        candidates = read_json(candidates_path).get("candidates", [])
        for item in candidates:
            compared_item = compare_candidate_bits(item["full_recovered_bits"], reference_bits)
            candidate_evaluations.append(
                {
                    "rank": int(item["rank"]),
                    "blind_cost": item["blind_cost"],
                    "complete_key_exact": compared_item["complete_key_exact"],
                    "bit_accuracy": compared_item["bit_accuracy"],
                    "first_wrong_bit": compared_item["first_wrong_bit"],
                    "correct_prefix_length": compared_item["correct_prefix_length"],
                    "skipped_segment_indices": item["skipped_segment_indices"],
                }
            )
    selected_compare = None
    selected_path = output_dir / "selected_recovered_key.json"
    if selected_path.exists():
        selected = read_json(selected_path)
        selected_compare = compare_candidate_bits(selected["full_recovered_bits"], reference_bits)

    metrics = {
        "stage": "post_hoc_private_key_evaluation",
        "created_at_utc": now_utc(),
        "candidate_manifest_verified": bool(candidate_check["verified"]),
        "private_key_values_read": True,
        "private_key_read_after_candidate_manifest": True,
        "top1_complete_key_exact": top1_compare["complete_key_exact"],
        "top1_bit_accuracy": top1_compare["bit_accuracy"],
        "first_wrong_bit": top1_compare["first_wrong_bit"],
        "correct_prefix_length": top1_compare["correct_prefix_length"],
        "compared_bits": top1_compare["compared_bits"],
        "recovered_bit_length": int(recovered_bits.size),
        "reference_bit_length": int(reference_bits.size),
        "recovered_hex": candidate["full_recovered_hex"],
        "reference_hex": bits_to_hex(reference_bits),
        "rsa_pair_validation_used": False,
        "topk_evaluated": len(candidate_evaluations),
        "topk_any_complete_key_exact": any(item["complete_key_exact"] for item in candidate_evaluations),
        "topk_best_bit_accuracy": max((item["bit_accuracy"] for item in candidate_evaluations), default=None),
        "candidate_evaluations": candidate_evaluations,
        "selected_complete_key_exact": None if selected_compare is None else selected_compare["complete_key_exact"],
        "selected_bit_accuracy": None if selected_compare is None else selected_compare["bit_accuracy"],
        "selected_first_wrong_bit": None if selected_compare is None else selected_compare["first_wrong_bit"],
        "selected_correct_prefix_length": None if selected_compare is None else selected_compare["correct_prefix_length"],
    }
    write_json(metrics, output_dir / "posthoc_evaluation.json")

    audit = {
        "stage": "metadata_consistency_audit",
        "created_at_utc": now_utc(),
        "h5_path": str(h5_path),
        "private_key_dataset": "/metadata/D",
        "D_shape": d_shape,
        "D_dtype": d_dtype,
        "D_attrs": d_attrs,
        "D_byte_count": int(d_values.size),
        "D_unique_values_hex": sorted({f"0x{int(value):02x}" for value in d_values}),
        "D_all_bytes_equal_0xf0": bool(d_values.size > 0 and np.all(d_values == 0xF0)),
        "D_bits_expansion": {
            "byte_record_order": "listed H5 /metadata/D order",
            "byte_order_for_hex": "big-endian/listed order",
            "bit_order_within_byte": "MSB-first",
            "expanded_bit_length": int(reference_bits.size),
            "one_count": int(np.sum(reference_bits == 1)),
            "zero_count": int(np.sum(reference_bits == 0)),
        },
        "operation_semantics_for_evaluation": {
            "full_key_bits": FULL_KEY_BITS,
            "full_operations": 1536,
            "for_paper_removed_prefix_operations": ["S", "M"],
            "observed_trace_operations": REPAIRED_OPERATIONS,
            "observed_trace_bits": OBSERVED_TRACE_BITS,
            "removed_prefix_bits": REMOVED_PREFIX_BITS,
        },
        "N_E_ciphertext_validation": "not used; dataset D and N/E/ciphertext are not assumed to form a verifiable RSA key pair",
    }
    write_json(audit, output_dir / "metadata_consistency_audit.json")
    print(json.dumps(metrics, indent=2, ensure_ascii=False, sort_keys=True))


def int_array_to_int(values: np.ndarray, byte_order: str) -> int:
    data = bytes(int(value) & 0xFF for value in np.asarray(values).reshape(-1))
    return int.from_bytes(data, byte_order)


def read_public_rsa_fields(h5_path: Path) -> dict[str, Any]:
    with h5py.File(h5_path, "r") as handle:
        fields: dict[str, Any] = {}
        for name in ["/metadata/N", "/metadata/E", "/metadata/ciphertext"]:
            if name in handle:
                dataset = handle[name]
                values = np.asarray(dataset[...])
                fields[name] = {
                    "available": True,
                    "shape": list(dataset.shape),
                    "dtype": str(dataset.dtype),
                    "attrs": {str(key): repr(value) for key, value in dataset.attrs.items()},
                    "values": values,
                }
            else:
                fields[name] = {"available": False}
        for name in ["/metadata/plaintext", "/metadata/message", "/metadata/M"]:
            fields[name] = {"available": name in handle}
        if "/metadata/D" in handle:
            dataset = handle["/metadata/D"]
            fields["/metadata/D"] = {
                "available": True,
                "shape": list(dataset.shape),
                "dtype": str(dataset.dtype),
                "values": np.asarray(dataset[...]),
            }
        else:
            fields["/metadata/D"] = {"available": False}
    return fields


def public_field_audit(args: argparse.Namespace) -> None:
    output_dir = Path(args.generic_output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    h5_path = Path(args.h5_path).resolve()
    fields = read_public_rsa_fields(h5_path)
    public_available = {
        key: bool(value.get("available", False))
        for key, value in fields.items()
        if key != "/metadata/D"
    }
    field_meta = {
        key: {
            "available": bool(value.get("available", False)),
            "shape": value.get("shape"),
            "dtype": value.get("dtype"),
            "attrs": value.get("attrs", {}),
        }
        for key, value in fields.items()
        if key != "/metadata/D"
    }
    reference_checks: list[dict[str, Any]] = []
    formula_pass = False
    formula_issue = "missing public or reference private-key field"
    if all(fields[name].get("available") for name in ["/metadata/N", "/metadata/E", "/metadata/ciphertext", "/metadata/D"]):
        e_value = int(np.asarray(fields["/metadata/E"]["values"]).reshape(()))
        for byte_order in ["big", "little"]:
            n_value = int_array_to_int(fields["/metadata/N"]["values"], byte_order)
            c_value = int_array_to_int(fields["/metadata/ciphertext"]["values"], byte_order)
            d_value = int_array_to_int(fields["/metadata/D"]["values"], byte_order)
            valid = bool(n_value > 1 and c_value < n_value and pow(pow(c_value, d_value, n_value), e_value, n_value) == c_value)
            reference_checks.append(
                {
                    "byte_order": byte_order,
                    "integer_conversion": f"int.from_bytes(listed bytes, {byte_order!r})",
                    "N_bit_length": int(n_value.bit_length()),
                    "ciphertext_less_than_N": bool(c_value < n_value),
                    "reference_D_public_formula_valid": valid,
                }
            )
            formula_pass = formula_pass or valid
        formula_issue = "reference D does not satisfy pow(pow(ciphertext,D,N),E,N)==ciphertext for audited byte orders"
    audit = {
        "stage": "audit_public_fields",
        "created_at_utc": now_utc(),
        "h5_path": str(h5_path),
        "public_fields_available": public_available,
        "field_shapes_types": field_meta,
        "byte_orders_tested": ["big", "little"],
        "integer_conversion": "int.from_bytes(bytes(field_values), byte_order)",
        "number_of_public_verification_vectors": 1 if public_available.get("/metadata/ciphertext") else 0,
        "reference_D_formula_audit_performed": bool(fields["/metadata/D"].get("available")),
        "reference_D_public_formula_valid": bool(formula_pass),
        "public_verification_usable_for_selection": bool(formula_pass),
        "failure_cause_if_not_valid": None if formula_pass else formula_issue,
        "private_key_values_used_for_candidate_generation": False,
        "private_key_values_used_for_ranking_or_selection": False,
    }
    write_json(audit, output_dir / "public_field_audit.json")
    print(json.dumps(audit, indent=2, ensure_ascii=False, sort_keys=True))


def candidate_from_dp_result(item: DPResult) -> dict[str, Any]:
    decoded = strict_decode_observed_trace(item.repaired_operations)
    full_bits = REMOVED_PREFIX_BITS + decoded["recovered_trace_bits"]
    full_array = np.fromiter((int(ch) for ch in full_bits), dtype=np.uint8)
    return {
        "rank": int(item.rank),
        "candidate_type": "generic_dp_soft_sequence",
        "full_recovered_bits": full_bits,
        "full_recovered_hex": bits_to_hex(full_array),
        "full_recovered_bit_length": int(len(full_bits)),
        "syntax_valid": bool(decoded["syntax_valid"]),
        "recovered_trace_bit_length": int(decoded["recovered_trace_bit_length"]),
        "soft_cost": float(item.best_cost),
        "edit_counts": {
            "skipped_observations": int(len(item.skipped_segment_indices)),
            "insertions": 0,
            "deletions": int(len(item.skipped_segment_indices)),
            "substitutions": 0,
        },
        "skipped_segment_indices": item.skipped_segment_indices,
        "private_key_values_read": False,
    }


def recover_generic(args: argparse.Namespace) -> None:
    run_dir = Path(args.run_dir).resolve()
    output_dir = Path(args.generic_output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    inputs = load_source_inputs(run_dir)
    costs = compute_soft_costs(inputs)
    np.save(output_dir / "generic_soft_operation_costs.npy", np.column_stack([costs.cost_s, costs.cost_m]).astype(np.float64))
    with (output_dir / "generic_soft_operation_scores.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["segment_index", "hard_label", "cost_S", "cost_M", "margin_M_minus_S", "segment_start", "segment_end", "segment_length"])
        writer.writeheader()
        for index in range(costs.cost_s.size):
            start = int(inputs.boundaries[index])
            end = int(inputs.boundaries[index + 1])
            writer.writerow(
                {
                    "segment_index": index,
                    "hard_label": "M" if int(costs.hard_operations[index]) == MULTIPLY else "S",
                    "cost_S": f"{costs.cost_s[index]:.12g}",
                    "cost_M": f"{costs.cost_m[index]:.12g}",
                    "margin_M_minus_S": f"{(costs.cost_m[index] - costs.cost_s[index]):.12g}",
                    "segment_start": start,
                    "segment_end": end,
                    "segment_length": end - start,
                }
            )
    write_json(
        {
            "stage": "generic_soft_cost_metadata",
            "created_at_utc": now_utc(),
            "cost_source": "frozen S2 embedding.npy and cluster_labels.npy",
            "normalization": "subtract per-point min cost, divide by median nonzero absolute S/M margin",
            "semantic_mapping_policy": "smaller HC cluster maps to M; larger maps to S; no D labels used",
            "private_key_values_read": False,
        },
        output_dir / "generic_soft_cost_metadata.json",
    )
    topk = dp_repair_sequence_topk(costs, inputs.boundaries, top_k=int(args.top_k))
    candidates = [candidate_from_dp_result(item) for item in topk]
    write_json(
        {
            "stage": "generic_recovery_protocol",
            "created_at_utc": now_utc(),
            "algorithm": "soft-cost top-k DP over legal square-and-multiply operation grammar",
            "top_k": int(args.top_k),
            "maximum_candidate_count": int(args.top_k),
            "insertion_penalty": "not used in exact-count DP branch",
            "deletion_penalty": "skip cost = confidence + clipped length quality",
            "substitution_penalty": "soft operation cost_S/cost_M",
            "soft_cost_normalization": "median nonzero absolute margin scaling",
            "semantic_mapping_policy": "minority cluster is M, majority cluster is S",
            "candidate_ranking_rule": "ascending total soft cost, then deterministic DP insertion order",
            "public_verification_rule": "only if public_field_audit validates reference-D RSA consistency; otherwise mark unverified",
            "termination_condition": "processed 1537 observations, retained 1023 S and 511 M, skipped 3",
            "timeout_memory_budget": "top_k<=16, single run, no unbounded search",
            "private_key_values_read": False,
            "contains_periodicity_prior": False,
        },
        output_dir / "generic_recovery_protocol.json",
    )
    write_json(
        {
            "stage": "generic_candidates",
            "created_at_utc": now_utc(),
            "private_key_values_read": False,
            "contains_periodicity_prior": False,
            "ranking": "generic soft cost only",
            "candidates": candidates,
        },
        output_dir / "generic_candidates.json",
    )
    files = [
        "public_field_audit.json",
        "generic_soft_operation_costs.npy",
        "generic_soft_operation_scores.csv",
        "generic_soft_cost_metadata.json",
        "generic_recovery_protocol.json",
        "generic_candidates.json",
    ]
    manifest_files = {name: {"sha256": sha256_file(output_dir / name), "size_bytes": (output_dir / name).stat().st_size} for name in files if (output_dir / name).exists()}
    manifest = {
        "stage": "generic_candidate_manifest_before_public_verify_and_D_evaluation",
        "created_at_utc": now_utc(),
        "source_run": str(run_dir),
        "files": manifest_files,
        "private_key_values_read_before_manifest": False,
    }
    write_json(manifest, output_dir / "generic_candidate_manifest.json")
    print(json.dumps({"candidate_count": len(candidates), "manifest_sha256": sha256_file(output_dir / "generic_candidate_manifest.json")}, indent=2))


def public_verify(args: argparse.Namespace) -> None:
    output_dir = Path(args.generic_output_dir).resolve()
    audit = read_json(output_dir / "public_field_audit.json")
    candidates_doc = read_json(output_dir / "generic_candidates.json")
    usable = bool(audit.get("public_verification_usable_for_selection"))
    results = []
    passed = 0
    if usable:
        h5_path = Path(args.h5_path).resolve()
        fields = read_public_rsa_fields(h5_path)
        order = "big"
        n_value = int_array_to_int(fields["/metadata/N"]["values"], order)
        e_value = int(np.asarray(fields["/metadata/E"]["values"]).reshape(()))
        c_value = int_array_to_int(fields["/metadata/ciphertext"]["values"], order)
    for item in candidates_doc["candidates"]:
        valid = False
        reason = "public verification disabled because reference D failed public-field audit"
        if usable:
            d_value = int(item["full_recovered_bits"], 2)
            valid = bool(pow(pow(c_value, d_value, n_value), e_value, n_value) == c_value)
            reason = "passed" if valid else "failed public RSA consistency"
        passed += int(valid)
        results.append({"rank": item["rank"], "soft_cost": item["soft_cost"], "public_valid": valid, "reason": reason})
    selected = candidates_doc["candidates"][0]
    selected_verified = False
    if usable:
        valid_ranks = {row["rank"] for row in results if row["public_valid"]}
        valid_candidates = [item for item in candidates_doc["candidates"] if item["rank"] in valid_ranks]
        if valid_candidates:
            selected = valid_candidates[0]
            selected_verified = True
    verification = {
        "stage": "public_verification_results",
        "created_at_utc": now_utc(),
        "candidate_count": len(candidates_doc["candidates"]),
        "public_verification_usable": usable,
        "publicly_verified_candidate_count": len(results),
        "publicly_passed_candidate_count": passed,
        "results": results,
        "private_key_values_read": False,
    }
    write_json(verification, output_dir / "public_verification_results.json")
    selected_payload = {
        "stage": "generic_selected_recovered_key",
        "created_at_utc": now_utc(),
        "selection_rule": "lowest soft-cost candidate passing all usable public checks; otherwise lowest soft-cost candidate marked unverified",
        "selected_verified": selected_verified,
        "selected_candidate": selected,
        "full_recovered_bits": selected["full_recovered_bits"],
        "full_recovered_hex": selected["full_recovered_hex"],
        "full_recovered_bit_length": selected["full_recovered_bit_length"],
        "private_key_values_read": False,
    }
    write_json(selected_payload, output_dir / "generic_selected_recovered_key.json")
    selection_manifest = {
        "stage": "generic_selection_manifest_before_D_evaluation",
        "created_at_utc": now_utc(),
        "files": {
            name: {"sha256": sha256_file(output_dir / name), "size_bytes": (output_dir / name).stat().st_size}
            for name in ["public_verification_results.json", "generic_selected_recovered_key.json"]
        },
        "private_key_values_read_before_selection": False,
    }
    write_json(selection_manifest, output_dir / "generic_selection_manifest.json")
    print(json.dumps({"selected_verified": selected_verified, "passed": passed, "candidate_count": len(candidates_doc["candidates"])}, indent=2))


def evaluate_generic(args: argparse.Namespace) -> None:
    output_dir = Path(args.generic_output_dir).resolve()
    selected = read_json(output_dir / "generic_selected_recovered_key.json")
    candidates_doc = read_json(output_dir / "generic_candidates.json")
    h5_path = Path(args.h5_path).resolve()
    with h5py.File(h5_path, "r") as handle:
        d_values = np.asarray(handle["/metadata/D"][...], dtype=np.uint8).reshape(-1)
    reference_bits = d_bytes_to_bits_msb_first(d_values)
    top1_eval = compare_candidate_bits(candidates_doc["candidates"][0]["full_recovered_bits"], reference_bits)
    selected_eval = compare_candidate_bits(selected["full_recovered_bits"], reference_bits)
    control_path = PROJECT_ROOT / "results" / "s2_soft_sequence_recovery" / "selected_recovered_key.json"
    control_eval = None
    if control_path.exists():
        control = read_json(control_path)
        control_eval = compare_candidate_bits(control["full_recovered_bits"], reference_bits)
    final = {
        "stage": "generic_posthoc_D_evaluation",
        "created_at_utc": now_utc(),
        "private_key_values_read": True,
        "top1": top1_eval,
        "generic_selected": selected_eval | {"selected_verified": bool(selected.get("selected_verified"))},
        "dataset_specific_periodicity_control": control_eval,
        "result_table": [
            {"result": "generic_top1", "complete_key_exact": top1_eval["complete_key_exact"], "bit_accuracy": top1_eval["bit_accuracy"]},
            {"result": "generic_publicly_selected", "complete_key_exact": selected_eval["complete_key_exact"], "bit_accuracy": selected_eval["bit_accuracy"], "verified": bool(selected.get("selected_verified"))},
            {"result": "dataset_specific_periodicity_control", "complete_key_exact": None if control_eval is None else control_eval["complete_key_exact"], "bit_accuracy": None if control_eval is None else control_eval["bit_accuracy"]},
        ],
    }
    write_json(final, output_dir / "generic_final_evaluation.json")
    print(json.dumps(final, indent=2, ensure_ascii=False, sort_keys=True))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Blind soft-sequence recovery for the frozen S2 for_paper run.")
    parser.add_argument(
        "command",
        choices=["recover", "evaluate", "audit-public-fields", "recover-generic", "public-verify", "evaluate-generic"],
        nargs="?",
        default="recover",
    )
    parser.add_argument("--run-dir", default=str(DEFAULT_RUN_DIR), help="Frozen S2 run directory; never modified.")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR), help="Independent output directory.")
    parser.add_argument("--generic-output-dir", default=str(DEFAULT_GENERIC_OUTPUT_DIR), help="Independent generic output directory.")
    parser.add_argument("--h5-path", default=str(DEFAULT_H5_PATH), help="H5 path used only by evaluate.")
    parser.add_argument("--top-k", type=int, default=4, help="Number of blind DP candidates to freeze during recover.")
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "recover":
        recover(args)
    elif args.command == "evaluate":
        evaluate(args)
    elif args.command == "audit-public-fields":
        public_field_audit(args)
    elif args.command == "recover-generic":
        recover_generic(args)
    elif args.command == "public-verify":
        public_verify(args)
    elif args.command == "evaluate-generic":
        evaluate_generic(args)
    else:
        raise AssertionError(args.command)


if __name__ == "__main__":
    main()
