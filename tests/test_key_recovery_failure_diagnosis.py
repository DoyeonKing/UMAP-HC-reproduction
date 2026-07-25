from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = PROJECT_ROOT / "scripts" / "diagnose_key_recovery_failure.py"
SPEC = importlib.util.spec_from_file_location("diagnose_key_recovery_failure", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
diag = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = diag
SPEC.loader.exec_module(diag)


def probs_for_ops(ops: list[int], confidence: float = 0.99) -> np.ndarray:
    rows = []
    for op in ops:
        rows.append([confidence, 1.0 - confidence] if op == 0 else [1.0 - confidence, confidence])
    return np.asarray(rows, dtype=np.float64)


def test_reference_operations_decode_true_key_exactly() -> None:
    bits = "1101"
    ops = diag.reference_operations_from_bits(bits)
    decoded = diag.strict_square_multiply_decode(ops, prepend_msb_one=True)
    assert decoded.recovered_key_bits == bits
    assert decoded.syntax_valid


def test_oracle_insertions_and_substitutions_restore_key(tmp_path: Path) -> None:
    truth = "1101"
    reference = diag.reference_operations_from_bits(truth)
    predicted = np.asarray([0, 1, 1, 0, 0, 0], dtype=np.int8)
    alignment = diag.levenshtein_alignment(reference, predicted)
    summary = diag.oracle_ablations(
        true_bits=truth,
        reference_ops=reference,
        predicted_ops=predicted,
        alignment_rows=alignment,
        out_dir=tmp_path,
    )
    results = {item["ablation"]: item for item in summary["results"]}
    assert results["A_reference_operations_to_strict"]["complete_key_exact"]
    assert results["D_remove_insertions_and_fix_substitutions"]["complete_key_exact"]


def test_beam_pruning_audit_detects_pruned_true_prefix(tmp_path: Path) -> None:
    ext = diag.load_extension_module()
    probs = probs_for_ops([0, 1, 0, 1])
    config = {
        "top_k": 1,
        "max_observed_per_bit": 4,
        "extra_operation_penalty": 1.25,
        "extra_low_confidence_bonus": 0.50,
        "missing_operation_penalty": 1.75,
    }
    summary = diag.beam_pruning_audit(
        ext_module=ext,
        true_bits="101",
        probs=probs,
        config=config,
        out_dir=tmp_path,
    )
    assert summary["first_true_prefix_pruned_bit"] is not None
    assert (tmp_path / "true_prefix_survival.csv").exists()


def test_constrained_true_key_path_reads_truth_only_as_diagnostic(tmp_path: Path) -> None:
    ext = diag.load_extension_module()
    probs = probs_for_ops([0, 1, 0])
    boundaries = np.asarray([0, 10, 20, 30], dtype=np.int64)
    labels = np.asarray([0, 1, 0])
    confidence_rows = [
        {
            "P_S": str(row[0]),
            "P_M": str(row[1]),
            "confidence_margin": str(abs(row[0] - row[1])),
            "distance_to_S": "0.0",
            "distance_to_M": "1.0",
            "segment_length_zscore": "0.0",
        }
        for row in probs
    ]
    config = {
        "max_observed_per_bit": 4,
        "extra_operation_penalty": 1.25,
        "extra_low_confidence_bonus": 0.50,
        "missing_operation_penalty": 1.75,
    }
    summary = diag.constrained_true_key_path(
        ext_module=ext,
        true_bits="110",
        probs=probs,
        predicted_ops=np.asarray([0, 1, 0], dtype=np.int8),
        boundaries=boundaries,
        labels=labels,
        confidence_rows=confidence_rows,
        config=config,
        best_candidate_cost=999.0,
        out_dir=tmp_path,
    )
    assert summary["diagnostic_only"]
    assert summary["private_key_values_read"]
    assert summary["true_key_path_reachable"]
    assert (tmp_path / "true_key_alignment.csv").exists()
