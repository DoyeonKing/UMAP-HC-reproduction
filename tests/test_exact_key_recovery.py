from __future__ import annotations

import importlib.util
import hashlib
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = PROJECT_ROOT / "scripts" / "exact_key_recovery.py"
SPEC = importlib.util.spec_from_file_location("exact_key_recovery", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
exact = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = exact
SPEC.loader.exec_module(exact)


def probs_for_ops(ops: list[int], confidence: float = 0.99) -> np.ndarray:
    rows = []
    for op in ops:
        rows.append([confidence, 1.0 - confidence] if op == 0 else [1.0 - confidence, confidence])
    return np.asarray(rows, dtype=np.float64)


def tiny_config(bits: int) -> dict[str, object]:
    return {
        "expected_full_bits": bits,
        "observed_trace_bits": bits - 1,
        "prepend_removed_prefix": "1",
        "max_observed_per_bit": 4,
        "extra_operation_penalty": 1.25,
        "extra_low_confidence_bonus": 0.50,
        "missing_operation_penalty": 1.75,
        "ranking_rule": "total_cost, then lexicographic bits, no D",
    }


def test_no_error_exact_dp_recovers_correct_key() -> None:
    result = exact.exact_soft_square_multiply_decode(probs_for_ops([0, 1, 0, 0, 1]), config=tiny_config(4))
    assert result["recovered_bits"] == "1101"


def test_one_substitution_exact_dp_recovers_correct_key() -> None:
    probs = probs_for_ops([0, 0, 0])
    probs[1] = [0.55, 0.45]
    result = exact.exact_soft_square_multiply_decode(probs, config=tiny_config(3))
    assert result["recovered_bits"] == "110"
    assert result["substitution_count"] >= 1


def test_one_insertion_exact_dp_recovers_correct_key() -> None:
    probs = probs_for_ops([0, 1, 1, 0])
    result = exact.exact_soft_square_multiply_decode(probs, config=tiny_config(3))
    assert result["recovered_bits"] == "110"
    assert result["insertion_count"] >= 1


def test_one_deletion_exact_dp_recovers_correct_key() -> None:
    probs = probs_for_ops([0, 1])
    result = exact.exact_soft_square_multiply_decode(probs, config=tiny_config(3))
    assert result["recovered_bits"] == "101"
    assert result["deletion_count"] >= 1


def test_exact_dp_keeps_path_that_beam_one_prunes() -> None:
    ext = exact.load_extension_module()
    # After the first decoded suffix bit, the locally cheapest prefix is "0";
    # the globally cheapest full key is "110".  Top-1 beam prunes that "1"
    # prefix, but exact DP keeps it.
    probs = np.asarray(
        [
            [0.99, 0.01],
            [0.45, 0.55],
            [0.99, 0.01],
        ],
        dtype=np.float64,
    )
    cfg = tiny_config(3)
    beam = ext.soft_square_multiply_topk_decode(probs, top_k=1, expected_bits=2, config=cfg)
    result = exact.exact_soft_square_multiply_decode(probs, config=cfg, ext_module=ext)
    assert beam[0]["recovered_bits"] != result["recovered_bits"]
    assert result["recovered_bits"] == "110"


def test_exact_decode_stage_does_not_read_d(monkeypatch: pytest.MonkeyPatch) -> None:
    def forbidden_file(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("D/H5 access is forbidden in exact candidate generation")

    monkeypatch.setattr(h5py, "File", forbidden_file)
    result = exact.exact_soft_square_multiply_decode(probs_for_ops([0]), config=tiny_config(2))
    assert result["recovered_bits"] == "10"


def test_locked_run_path_contract() -> None:
    assert exact.DEFAULT_RUN_DIR.name == exact.RUN_ID
    assert "followup_paper_experiments" in str(exact.DEFAULT_RUN_DIR)


def test_locked_run_files_are_unmodified_if_present() -> None:
    expected = {
        "predicted_operations.npy": "b74fe8f4245ea5f79e97f9ed6cfe192ed5dd7b8e655cd3dfbb4f622d94ec3d8a",
        "embedding.npy": "b8f30a731021ca8b6514c6627b00e4cc3f08578b09691bed7e560456a39f4aad",
        "cluster_labels.npy": "fe735b91321e658c659ebc6527700571307e4a2843fa10d94b78f9f46ca1d068",
        "boundaries.npy": "7e509ce4d0a728d1a16aef36d3254dcb0167675fe049702ea95e0701f6e11066",
    }
    if not exact.DEFAULT_RUN_DIR.exists():
        pytest.skip("locked S2 run not available in this environment")
    for name, digest in expected.items():
        path = exact.DEFAULT_RUN_DIR / name
        assert path.exists()
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
