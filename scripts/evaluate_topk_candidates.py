from __future__ import annotations

import argparse
import csv
import json
import sys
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
DEFAULT_H5 = PROJECT_ROOT.parent / "02_北邮网安-孙绍飞" / "SPA-GPT-reproduction" / "data" / "3-FPGA_noDelay_RSA.h5"


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def d_bits(h5_path: Path) -> str:
    with h5py.File(h5_path, "r") as handle:
        values = np.asarray(handle["/metadata/D"][...], dtype=np.uint8).reshape(-1)
    return "".join(str((int(byte) >> shift) & 1) for byte in values for shift in range(7, -1, -1))


def reference_ops(bits: str) -> np.ndarray:
    ops = []
    for ch in bits:
        ops.append(0)
        if ch == "1":
            ops.append(1)
    return np.asarray(ops[2:], dtype=np.int8)


def compare(bits: str, truth: str) -> dict[str, Any]:
    n = min(len(bits), len(truth))
    matches = [bits[i] == truth[i] for i in range(n)]
    first = next((i for i, ok in enumerate(matches) if not ok), None)
    prefix = 0
    for ok in matches:
        if not ok:
            break
        prefix += 1
    return {
        "bit_accuracy": sum(matches) / n if n else 0.0,
        "complete_key_exact": bits == truth,
        "first_wrong_bit": first,
        "correct_prefix_length": prefix,
    }


def align_ops(reference: np.ndarray, predicted: np.ndarray) -> tuple[dict[str, int], list[dict[str, Any]]]:
    n, m = len(reference), len(predicted)
    dp = np.zeros((n + 1, m + 1), dtype=np.int32)
    for i in range(1, n + 1):
        dp[i, 0] = i
    for j in range(1, m + 1):
        dp[0, j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            dp[i, j] = min(dp[i - 1, j] + 1, dp[i, j - 1] + 1, dp[i - 1, j - 1] + int(reference[i - 1] != predicted[j - 1]))
    rows = []
    counts = {"insertion_count": 0, "deletion_count": 0, "substitution_count": 0, "match_count": 0}
    i, j = n, m
    while i or j:
        if i and j and dp[i, j] == dp[i - 1, j - 1] + int(reference[i - 1] != predicted[j - 1]):
            edit = "match" if reference[i - 1] == predicted[j - 1] else "substitution"
            counts[f"{edit}_count"] += 1
            rows.append({"reference_index": i - 1, "predicted_index": j - 1, "reference_operation": int(reference[i - 1]), "predicted_operation": int(predicted[j - 1]), "edit_type": edit})
            i -= 1
            j -= 1
        elif j and dp[i, j] == dp[i, j - 1] + 1:
            counts["insertion_count"] += 1
            rows.append({"reference_index": None, "predicted_index": j - 1, "reference_operation": None, "predicted_operation": int(predicted[j - 1]), "edit_type": "insertion"})
            j -= 1
        else:
            counts["deletion_count"] += 1
            rows.append({"reference_index": i - 1, "predicted_index": None, "reference_operation": int(reference[i - 1]), "predicted_operation": None, "edit_type": "deletion"})
            i -= 1
    rows.reverse()
    return counts, rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--extension-dir", default=str(DEFAULT_EXT_DIR))
    parser.add_argument("--run-dir", default=str(DEFAULT_RUN_DIR))
    parser.add_argument("--h5-path", default=str(DEFAULT_H5))
    args = parser.parse_args()
    ext = Path(args.extension_dir)
    truth = d_bits(Path(args.h5_path))
    candidates = [json.loads(line) for line in (ext / "topk_candidates.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    evals = []
    true_rank = None
    true_cost = None
    for item in candidates:
        c = compare(item["recovered_bits"], truth)
        row = {"rank": item["rank"], "total_cost": item["total_cost"], **c}
        if c["complete_key_exact"] and true_rank is None:
            true_rank = item["rank"]
            true_cost = item["total_cost"]
        evals.append(row)
    with (ext / "topk_evaluation.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(evals[0].keys()))
        writer.writeheader()
        writer.writerows(evals)
    predicted = np.asarray(np.load(Path(args.run_dir) / "predicted_operations.npy"), dtype=np.int8)
    boundaries = np.load(Path(args.run_dir) / "boundaries.npy")
    labels = np.load(Path(args.run_dir) / "cluster_labels.npy")
    ref_ops = reference_ops(truth)
    counts, rows = align_ops(ref_ops, predicted)
    with (ext / "alignment_error_profile.csv").open("w", encoding="utf-8", newline="") as handle:
        fields = ["predicted_index", "reference_index", "predicted_operation", "reference_operation", "edit_type", "segment_start", "segment_end", "segment_length", "cluster_label"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            pi = row["predicted_index"]
            if pi is None:
                extra = {"segment_start": None, "segment_end": None, "segment_length": None, "cluster_label": None}
            else:
                extra = {"segment_start": int(boundaries[pi]), "segment_end": int(boundaries[pi + 1]), "segment_length": int(boundaries[pi + 1] - boundaries[pi]), "cluster_label": int(labels[pi])}
            writer.writerow({**row, **extra})
    first_failure = next((idx for idx, row in enumerate(rows) if row["edit_type"] != "match"), None)
    prefix = 0
    for row in rows:
        if row["edit_type"] != "match":
            break
        prefix += 1
    suffix = 0
    for row in reversed(rows):
        if row["edit_type"] != "match":
            break
        suffix += 1
    alignment_summary = {
        "predicted_operation_count": int(len(predicted)),
        "reference_operation_count": int(len(ref_ops)),
        **counts,
        "normalized_edit_similarity": 1.0 - (counts["insertion_count"] + counts["deletion_count"] + counts["substitution_count"]) / max(len(predicted), len(ref_ops)),
        "first_failure_index": first_failure,
        "longest_exact_prefix": prefix,
        "longest_exact_suffix": suffix,
    }
    (ext / "alignment_summary.json").write_text(json.dumps(alignment_summary, indent=2, ensure_ascii=False, sort_keys=True), encoding="utf-8")
    summary = {
        "stage": "topk_posthoc_evaluation",
        "created_at_utc": now(),
        "top1_bit_accuracy": evals[0]["bit_accuracy"],
        "top1_complete_key_exact": evals[0]["complete_key_exact"],
        "best_topk_bit_accuracy": max(row["bit_accuracy"] for row in evals),
        "true_key_rank": true_rank,
        "top10_hit": true_rank is not None and true_rank <= 10,
        "top100_hit": true_rank is not None and true_rank <= 100,
        "top1000_hit": true_rank is not None and true_rank <= 1000,
        "true_key_candidate_cost": true_cost,
        "true_key_in_candidate_set": true_rank is not None,
        "private_key_values_read": True,
    }
    (ext / "topk_evaluation_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
