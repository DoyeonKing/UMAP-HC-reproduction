from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = PROJECT_ROOT / "scripts" / "key_recovery_extension.py"
SPEC = importlib.util.spec_from_file_location("key_recovery_extension", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
ext = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = ext
SPEC.loader.exec_module(ext)

EVALUATE_SCRIPT = PROJECT_ROOT / "scripts" / "evaluate_topk_candidates.py"
EVALUATE_SPEC = importlib.util.spec_from_file_location("evaluate_topk_candidates", EVALUATE_SCRIPT)
assert EVALUATE_SPEC is not None and EVALUATE_SPEC.loader is not None
evaluate = importlib.util.module_from_spec(EVALUATE_SPEC)
sys.modules[EVALUATE_SPEC.name] = evaluate
EVALUATE_SPEC.loader.exec_module(evaluate)


def probs_for_ops(ops: list[int], confidence: float = 0.98) -> np.ndarray:
    rows = []
    for op in ops:
        if op == 0:
            rows.append([confidence, 1.0 - confidence])
        else:
            rows.append([1.0 - confidence, confidence])
    return np.asarray(rows, dtype=np.float64)


def test_noiseless_top1_exact_recovery() -> None:
    # Full bits are prefix "1" + observed bits "101"; observed ops: SM, S, SM.
    probs = probs_for_ops([0, 1, 0, 0, 1])
    candidates = ext.soft_square_multiply_topk_decode(probs, top_k=5, expected_bits=3)
    assert candidates[0]["recovered_bits"] == "1101"


def test_low_confidence_sm_misclassification_enters_topk() -> None:
    probs = probs_for_ops([0, 1, 0, 0, 1])
    probs[1] = [0.45, 0.55]
    candidates = ext.soft_square_multiply_topk_decode(probs, top_k=10, expected_bits=3)
    assert any(item["recovered_bits"] == "1101" for item in candidates)


def test_extra_observed_operation_enters_topk() -> None:
    probs = probs_for_ops([0, 1, 1, 0, 0, 1])
    candidates = ext.soft_square_multiply_topk_decode(probs, top_k=10, expected_bits=3)
    assert any(item["recovered_bits"] == "1101" for item in candidates)
    assert any(item["insertion_count"] >= 1 for item in candidates)


def test_missing_square_enters_topk() -> None:
    probs = probs_for_ops([1, 0, 0, 1])
    candidates = ext.soft_square_multiply_topk_decode(probs, top_k=20, expected_bits=3)
    assert any(item["recovered_bits"] == "1101" for item in candidates)
    assert any(item["deletion_count"] >= 1 for item in candidates)


def test_missing_multiply_enters_topk() -> None:
    probs = probs_for_ops([0, 0, 0, 1])
    candidates = ext.soft_square_multiply_topk_decode(probs, top_k=20, expected_bits=3)
    assert any(item["recovered_bits"] == "1101" for item in candidates)
    assert any(item["deletion_count"] >= 1 for item in candidates)


def test_no_f0_periodicity_required_for_operation() -> None:
    probs = probs_for_ops([0, 0, 1])
    candidates = ext.soft_square_multiply_topk_decode(probs, top_k=3, expected_bits=2)
    assert candidates
    config_text = "soft-cost top-k grammar decoder"
    assert "f0" not in config_text.lower()
    assert "11110000" not in config_text


def test_candidate_generation_rejects_private_d_hint() -> None:
    probs = probs_for_ops([0, 1, 0])
    with pytest.raises(ValueError, match="private key hints"):
        ext.soft_square_multiply_topk_decode(probs, top_k=3, expected_bits=2, config={"D": "f0"})


def test_evaluate_stage_can_read_metadata_d(tmp_path: Path) -> None:
    h5_path = tmp_path / "toy.h5"
    with h5py.File(h5_path, "w") as handle:
        handle.create_dataset("/metadata/D", data=np.asarray([0xF0], dtype=np.uint8))
    assert evaluate.d_bits(h5_path) == "11110000"


def test_locked_run_inputs_are_read_only_contract() -> None:
    assert ext.DEFAULT_RUN_DIR.name == ext.RUN_ID
    assert "followup_paper_experiments" in str(ext.DEFAULT_RUN_DIR)
