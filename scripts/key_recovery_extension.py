from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from umaphc.recovery import bits_to_hex  # noqa: E402

SQUARE = 0
MULTIPLY = 1
RUN_ID = "20260725-024725-402468_peakdistance_umap_hierarchical_s0"
DEFAULT_RUN_DIR = PROJECT_ROOT / "results" / "followup_paper_experiments" / "runs" / RUN_ID
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "results" / "key_recovery_extension" / RUN_ID
DEFAULT_TOP_K = 1000
FULL_BITS = 1024
OBSERVED_BITS = 1023
FORBIDDEN_PRIVATE_KEY_HINT_NAMES = {
    "d",
    "private_d",
    "private_key",
    "reference_bits",
    "reference_d",
    "truth_bits",
    "true_bits",
    "true_d",
}


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(data: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, sort_keys=True), encoding="utf-8")


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def reject_private_key_hints(config: dict[str, Any]) -> None:
    """Guard the candidate-generation phase against accidental D leakage.

    This extension is intentionally blind to the private exponent.  The
    post-hoc evaluator may read `/metadata/D`, but candidate generation and
    ranking must reject any explicit private-key hint in its configuration.
    """

    present = sorted(
        str(key)
        for key in config
        if str(key).lower() in FORBIDDEN_PRIVATE_KEY_HINT_NAMES
    )
    if present:
        raise ValueError(f"candidate generation cannot read/use private key hints: {present}")


def load_s2(run_dir: Path) -> dict[str, np.ndarray]:
    return {
        "predicted_operations": np.asarray(np.load(run_dir / "predicted_operations.npy"), dtype=np.int8).reshape(-1),
        "boundaries": np.asarray(np.load(run_dir / "boundaries.npy"), dtype=np.int64).reshape(-1),
        "embedding": np.asarray(np.load(run_dir / "embedding.npy"), dtype=np.float64),
        "cluster_labels": np.asarray(np.load(run_dir / "cluster_labels.npy")).reshape(-1),
    }


def cluster_semantics(cluster_labels: np.ndarray) -> tuple[dict[int, str], dict[str, int]]:
    values, counts = np.unique(cluster_labels, return_counts=True)
    if values.size != 2:
        raise ValueError("expected two clusters")
    if counts[0] == counts[1]:
        raise ValueError("equal cluster sizes: S/M semantics unresolved")
    m_cluster = int(values[int(np.argmin(counts))])
    mapping = {int(v): ("M" if int(v) == m_cluster else "S") for v in values}
    sizes = {str(int(v)): int(c) for v, c in zip(values, counts)}
    return mapping, sizes


def medoid(points: np.ndarray) -> np.ndarray:
    if points.shape[0] == 1:
        return points[0]
    center = np.mean(points, axis=0)
    return points[int(np.argmin(np.linalg.norm(points - center, axis=1)))]


def soft_operation_scores(data: dict[str, np.ndarray]) -> tuple[np.ndarray, list[dict[str, Any]], dict[str, Any]]:
    embedding = data["embedding"]
    labels = data["cluster_labels"]
    boundaries = data["boundaries"]
    mapping, sizes = cluster_semantics(labels)
    centers: dict[str, dict[str, np.ndarray]] = {}
    for symbol in ("S", "M"):
        cluster = [k for k, v in mapping.items() if v == symbol][0]
        points = embedding[labels == cluster]
        centers[symbol] = {"centroid": np.mean(points, axis=0), "medoid": medoid(points)}
    dist_s = 0.5 * (
        np.linalg.norm(embedding - centers["S"]["centroid"], axis=1)
        + np.linalg.norm(embedding - centers["S"]["medoid"], axis=1)
    )
    dist_m = 0.5 * (
        np.linalg.norm(embedding - centers["M"]["centroid"], axis=1)
        + np.linalg.norm(embedding - centers["M"]["medoid"], axis=1)
    )
    diff = np.abs(dist_s - dist_m)
    temperature = float(np.median(diff[diff > 0])) if np.any(diff > 0) else 1.0
    temperature = max(temperature, 1.0e-9)
    logits = -np.vstack([dist_s, dist_m]).T / temperature
    logits -= logits.max(axis=1, keepdims=True)
    probs = np.exp(logits)
    probs /= probs.sum(axis=1, keepdims=True)
    lengths = np.diff(boundaries).astype(np.float64)
    z = (lengths - lengths.mean()) / (lengths.std() if lengths.std() else 1.0)
    hard = np.asarray([mapping[int(label)] for label in labels])
    rows = []
    for i in range(embedding.shape[0]):
        rows.append(
            {
                "operation_index": i,
                "hard_label": hard[i],
                "P_S": float(probs[i, 0]),
                "P_M": float(probs[i, 1]),
                "confidence_margin": float(abs(probs[i, 0] - probs[i, 1])),
                "distance_to_S": float(dist_s[i]),
                "distance_to_M": float(dist_m[i]),
                "segment_length": int(lengths[i]),
                "segment_length_zscore": float(z[i]),
            }
        )
    meta = {
        "stage": "operation_soft_score_generation",
        "created_at_utc": now_utc(),
        "score_source": "frozen S2 embedding.npy and cluster_labels.npy",
        "distance": "mean of Euclidean distance to class centroid and class medoid",
        "probability": "softmax over negative distances",
        "temperature": temperature,
        "temperature_policy": "median nonzero absolute distance difference, no D used",
        "semantic_mapping": mapping,
        "cluster_sizes": sizes,
        "private_key_values_read": False,
        "contains_f0_or_periodicity_prior": False,
    }
    return probs.astype(np.float64), rows, meta


def token_cost(pattern: list[int], probs: np.ndarray, start: int, end: int, config: dict[str, float]) -> tuple[float, dict[str, Any]]:
    observed = list(range(start, end))
    p = len(pattern)
    q = len(observed)
    dp = [[(math.inf, None) for _ in range(q + 1)] for _ in range(p + 1)]
    dp[0][0] = (0.0, None)
    for i in range(p + 1):
        for j in range(q + 1):
            base = dp[i][j][0]
            if not math.isfinite(base):
                continue
            if i < p and j < q:
                op = pattern[i]
                prob = max(float(probs[observed[j], op]), 1.0e-12)
                cost = -math.log(prob)
                best = base + cost
                if best < dp[i + 1][j + 1][0]:
                    dp[i + 1][j + 1] = (best, ("match", i, j, cost, op, observed[j]))
            if i < p:
                best = base + config["missing_operation_penalty"]
                if best < dp[i + 1][j][0]:
                    dp[i + 1][j] = (best, ("missing", i, j, config["missing_operation_penalty"], pattern[i], None))
            if j < q:
                margin = abs(float(probs[observed[j], 0] - probs[observed[j], 1]))
                best = base + config["extra_operation_penalty"] + config["extra_low_confidence_bonus"] * (1.0 - margin)
                if best < dp[i][j + 1][0]:
                    dp[i][j + 1] = (best, ("extra", i, j, best - base, None, observed[j]))
    cost = dp[p][q][0]
    events = []
    i, j = p, q
    while i or j:
        back = dp[i][j][1]
        if back is None:
            break
        kind, pi, oj, c, op, obs = back
        events.append({"edit_type": kind, "expected_operation": op, "observed_index": obs, "cost": float(c)})
        if kind == "match":
            i -= 1
            j -= 1
        elif kind == "missing":
            i -= 1
        else:
            j -= 1
    events.reverse()
    return float(cost), {"events": events}


@dataclass
class Candidate:
    bits: str
    cost: float
    observation_cost: float
    insertion_cost: float
    deletion_cost: float
    substitution_cost: float
    insertion_count: int
    deletion_count: int
    uncertain: list[int]
    path: list[dict[str, Any]]
    pos: int


def soft_square_multiply_topk_decode(
    probs: np.ndarray,
    *,
    top_k: int = DEFAULT_TOP_K,
    expected_bits: int = OBSERVED_BITS,
    prepend_removed_prefix: str = "1",
    config: dict[str, float] | None = None,
) -> list[dict[str, Any]]:
    cfg = {
        "max_observed_per_bit": 4,
        "extra_operation_penalty": 1.25,
        "extra_low_confidence_bonus": 0.50,
        "missing_operation_penalty": 1.75,
    }
    if config:
        reject_private_key_hints(config)
        cfg.update(config)
    beam: list[Candidate] = [Candidate("", 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0, [], [], 0)]
    n = probs.shape[0]
    for bit_index in range(expected_bits):
        next_beam: list[Candidate] = []
        for cand in beam:
            for bit, pattern in [(0, [SQUARE]), (1, [SQUARE, MULTIPLY])]:
                max_end = min(n, cand.pos + int(cfg["max_observed_per_bit"]))
                for end in range(cand.pos, max_end + 1):
                    cost, detail = token_cost(pattern, probs, cand.pos, end, cfg)
                    if not math.isfinite(cost):
                        continue
                    insertion_count = sum(1 for e in detail["events"] if e["edit_type"] == "extra")
                    deletion_count = sum(1 for e in detail["events"] if e["edit_type"] == "missing")
                    insertion_cost = sum(float(e["cost"]) for e in detail["events"] if e["edit_type"] == "extra")
                    deletion_cost = sum(float(e["cost"]) for e in detail["events"] if e["edit_type"] == "missing")
                    observation_cost = sum(float(e["cost"]) for e in detail["events"] if e["edit_type"] == "match")
                    margin = abs(float(probs[cand.pos, 0] - probs[cand.pos, 1])) if cand.pos < n else 0.0
                    uncertain = cand.uncertain + ([bit_index] if margin < 0.20 else [])
                    next_beam.append(
                        Candidate(
                            cand.bits + str(bit),
                            cand.cost + cost,
                            cand.observation_cost + observation_cost,
                            cand.insertion_cost + insertion_cost,
                            cand.deletion_cost + deletion_cost,
                            cand.substitution_cost,
                            cand.insertion_count + insertion_count,
                            cand.deletion_count + deletion_count,
                            uncertain,
                            [],
                            end,
                        )
                    )
        next_beam.sort(key=lambda item: (item.cost, item.bits, item.pos))
        beam = next_beam[:top_k]
    final: list[Candidate] = []
    for cand in beam:
        tail = n - cand.pos
        tail_cost = 0.0
        for obs in range(cand.pos, n):
            margin = abs(float(probs[obs, 0] - probs[obs, 1]))
            tail_cost += cfg["extra_operation_penalty"] + cfg["extra_low_confidence_bonus"] * (1.0 - margin)
        final.append(
            Candidate(
                cand.bits,
                cand.cost + tail_cost,
                cand.observation_cost,
                cand.insertion_cost + tail_cost,
                cand.deletion_cost,
                cand.substitution_cost,
                cand.insertion_count + tail,
                cand.deletion_count,
                cand.uncertain,
                [],
                n,
            )
        )
    final.sort(key=lambda item: (item.cost, item.bits))
    result = []
    for rank, cand in enumerate(final[:top_k], start=1):
        full_bits = prepend_removed_prefix + cand.bits
        arr = np.fromiter((int(ch) for ch in full_bits), dtype=np.uint8)
        result.append(
            {
                "rank": rank,
                "recovered_bits": full_bits,
                "recovered_hex": bits_to_hex(arr),
                "total_cost": float(cand.cost),
                "observation_cost": float(cand.observation_cost),
                "insertion_cost": float(cand.insertion_cost),
                "deletion_cost": float(cand.deletion_cost),
                "substitution_cost": float(cand.substitution_cost),
                "insertion_count": int(cand.insertion_count),
                "deletion_count": int(cand.deletion_count),
                "uncertain_bit_positions": cand.uncertain[:200],
                "complete_alignment_path": [],
            }
        )
    return result


def reconstruct_alignment_path(bits: str, probs: np.ndarray, config: dict[str, float]) -> list[dict[str, Any]]:
    observed_bits = bits[1:]
    pos = 0
    path = []
    for bit_index, char in enumerate(observed_bits):
        pattern = [SQUARE] if char == "0" else [SQUARE, MULTIPLY]
        best = None
        for end in range(pos, min(probs.shape[0], pos + int(config["max_observed_per_bit"])) + 1):
            cost, detail = token_cost(pattern, probs, pos, end, config)
            candidate = (cost, end, detail)
            if best is None or candidate[0] < best[0]:
                best = candidate
        assert best is not None
        cost, end, detail = best
        path.append({"bit_index": bit_index, "bit": int(char), "start": pos, "end": end, "cost": float(cost), "events": detail["events"]})
        pos = end
    if pos < probs.shape[0]:
        path.append({"tail_extra_start": pos, "tail_extra_count": int(probs.shape[0] - pos)})
    return path


def generate_extension(args: argparse.Namespace) -> None:
    run_dir = Path(args.run_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    data = load_s2(run_dir)
    probs, rows, meta = soft_operation_scores(data)
    np.save(output_dir / "operation_soft_scores.npy", probs)
    with (output_dir / "operation_confidence.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    write_json(meta, output_dir / "soft_score_metadata.json")
    config = {
        "stage": "soft_score_topk_recovery_config",
        "created_at_utc": now_utc(),
        "top_k": int(args.top_k),
        "expected_full_bits": FULL_BITS,
        "observed_trace_bits": OBSERVED_BITS,
        "prepend_removed_prefix": "1",
        "max_observed_per_bit": 4,
        "extra_operation_penalty": 1.25,
        "extra_low_confidence_bonus": 0.50,
        "missing_operation_penalty": 1.75,
        "ranking_rule": "total_cost, then lexicographic bits, no D",
        "private_key_values_read": False,
        "contains_periodicity_prior": False,
    }
    reject_private_key_hints(config)
    write_json(config, output_dir / "recovery_config.json")
    candidates = soft_square_multiply_topk_decode(probs, top_k=int(args.top_k), config=config)
    with (output_dir / "topk_candidates.csv").open("w", encoding="utf-8", newline="") as handle:
        fields = [
            "rank",
            "recovered_bits",
            "recovered_hex",
            "total_cost",
            "observation_cost",
            "insertion_cost",
            "deletion_cost",
            "substitution_cost",
            "insertion_count",
            "deletion_count",
            "uncertain_bit_positions",
        ]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for item in candidates:
            writer.writerow({field: item[field] for field in fields})
    top1_path = reconstruct_alignment_path(candidates[0]["recovered_bits"], probs, config)
    candidates[0]["complete_alignment_path"] = top1_path
    with (output_dir / "topk_candidates.jsonl").open("w", encoding="utf-8") as handle:
        for item in candidates:
            handle.write(json.dumps(item, ensure_ascii=False, sort_keys=True) + "\n")
    with (output_dir / "top1_alignment.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["bit_index", "bit", "start", "end", "event_count"])
        writer.writeheader()
        for step in top1_path:
            if "bit_index" in step:
                writer.writerow({"bit_index": step["bit_index"], "bit": step["bit"], "start": step["start"], "end": step["end"], "event_count": len(step["events"])})
    summary = {
        "stage": "soft_score_topk_recovery_summary",
        "created_at_utc": now_utc(),
        "candidate_count": len(candidates),
        "top1_total_cost": candidates[0]["total_cost"],
        "top1_insertion_count": candidates[0]["insertion_count"],
        "top1_deletion_count": candidates[0]["deletion_count"],
        "top1_substitution_count": 0,
        "private_key_values_read": False,
        "locked_run_files_read_only": True,
    }
    write_json(summary, output_dir / "recovery_summary.json")
    manifest = {
        "stage": "topk_candidate_manifest_before_D_evaluation",
        "created_at_utc": now_utc(),
        "files": {
            name: {"sha256": sha256_file(output_dir / name), "size_bytes": (output_dir / name).stat().st_size}
            for name in [
                "operation_soft_scores.npy",
                "operation_confidence.csv",
                "soft_score_metadata.json",
                "recovery_config.json",
                "topk_candidates.jsonl",
                "topk_candidates.csv",
                "top1_alignment.csv",
                "recovery_summary.json",
            ]
        },
    }
    write_json(manifest, output_dir / "candidate_manifest.json")
    print(json.dumps({"output_dir": str(output_dir), "candidate_count": len(candidates), "manifest_sha256": sha256_file(output_dir / "candidate_manifest.json")}, indent=2))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", default=str(DEFAULT_RUN_DIR))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    args = parser.parse_args(argv)
    generate_extension(args)


if __name__ == "__main__":
    main()
