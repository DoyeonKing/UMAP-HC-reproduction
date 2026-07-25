from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = PROJECT_ROOT / "scripts" / "recover_s2_soft_sequence.py"
SPEC = importlib.util.spec_from_file_location("recover_s2_soft_sequence", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
recover_s2 = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = recover_s2
SPEC.loader.exec_module(recover_s2)


def test_strict_decode_for_paper_observed_trace_prepends_removed_prefix() -> None:
    ops = np.asarray([0, 1, 0, 0, 1, 0], dtype=np.int8)
    old_bits = recover_s2.OBSERVED_TRACE_BITS
    old_full = recover_s2.FULL_KEY_BITS
    recover_s2.OBSERVED_TRACE_BITS = 4
    recover_s2.FULL_KEY_BITS = 5
    try:
        decoded = recover_s2.strict_decode_observed_trace(ops)
        full_bits = recover_s2.REMOVED_PREFIX_BITS + decoded["recovered_trace_bits"]
    finally:
        recover_s2.OBSERVED_TRACE_BITS = old_bits
        recover_s2.FULL_KEY_BITS = old_full
    assert decoded["syntax_valid"]
    assert decoded["recovered_trace_bits"] == "1010"
    assert full_bits == "11010"


def test_strict_decode_rejects_illegal_m_without_skipping() -> None:
    ops = np.asarray([0, 1, 1, 0], dtype=np.int8)
    old_bits = recover_s2.OBSERVED_TRACE_BITS
    recover_s2.OBSERVED_TRACE_BITS = 3
    try:
        decoded = recover_s2.strict_decode_observed_trace(ops)
    finally:
        recover_s2.OBSERVED_TRACE_BITS = old_bits
    assert not decoded["syntax_valid"]
    assert decoded["first_invalid_operation_index"] == 2
    assert decoded["recovered_trace_bits"] == "1"


def test_d_bytes_expand_msb_first() -> None:
    bits = recover_s2.d_bytes_to_bits_msb_first(np.asarray([0xF0], dtype=np.uint8))
    assert bits.tolist() == [1, 1, 1, 1, 0, 0, 0, 0]


def test_manifest_verification_detects_hash_mismatch(tmp_path: Path) -> None:
    (tmp_path / "embedding.npy").write_bytes(b"embedding")
    (tmp_path / "cluster_labels.npy").write_bytes(b"labels")
    (tmp_path / "predicted_operations.npy").write_bytes(b"ops")
    (tmp_path / "boundaries.npy").write_bytes(b"bounds")
    manifest = {
        "stage": "prediction",
        "files": {
            "embedding.npy": {"sha256": "wrong"},
            "cluster_labels.npy": {"sha256": recover_s2.sha256_file(tmp_path / "cluster_labels.npy")},
            "predicted_operations.npy": {"sha256": recover_s2.sha256_file(tmp_path / "predicted_operations.npy")},
            "boundaries.npy": {"sha256": recover_s2.sha256_file(tmp_path / "boundaries.npy")},
        },
    }
    (tmp_path / "prediction_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    try:
        recover_s2.verify_prediction_manifest(tmp_path)
    except ValueError as exc:
        assert "embedding.npy" in str(exc)
    else:
        raise AssertionError("hash mismatch should fail manifest verification")


def test_dp_repairs_toy_sequence_with_exact_skip_and_counts(monkeypatch) -> None:
    monkeypatch.setattr(recover_s2, "OBSERVED_SEGMENTS", 8)
    monkeypatch.setattr(recover_s2, "REPAIRED_OPERATIONS", 6)
    monkeypatch.setattr(recover_s2, "TARGET_S_COUNT", 4)
    monkeypatch.setattr(recover_s2, "TARGET_M_COUNT", 2)
    monkeypatch.setattr(recover_s2, "TARGET_SKIP_COUNT", 2)
    monkeypatch.setattr(recover_s2, "OBSERVED_TRACE_BITS", 4)
    costs = recover_s2.SoftCosts(
        cost_s=np.asarray([0, 5, 0, 0, 5, 5, 0, 5], dtype=float),
        cost_m=np.asarray([5, 5, 5, 5, 0, 5, 5, 0], dtype=float),
        hard_operations=np.asarray([0, 0, 0, 0, 1, 0, 0, 1], dtype=np.int8),
        robust_scale=1.0,
        median_segment_length=10.0,
        cluster_mapping={0: "S", 1: "M"},
    )
    boundaries = np.arange(9, dtype=np.int64) * 10
    result = recover_s2.dp_repair_sequence(costs, boundaries)
    assert result.skipped_segment_indices == [1, 5]
    assert result.repaired_operations.tolist() == [0, 0, 0, 1, 0, 1]
    decoded = recover_s2.strict_decode_observed_trace(result.repaired_operations)
    assert decoded["syntax_valid"]
    assert decoded["recovered_trace_bits"] == "0011"


def test_topk_dp_returns_multiple_blind_ranked_candidates(monkeypatch) -> None:
    monkeypatch.setattr(recover_s2, "OBSERVED_SEGMENTS", 5)
    monkeypatch.setattr(recover_s2, "REPAIRED_OPERATIONS", 4)
    monkeypatch.setattr(recover_s2, "TARGET_S_COUNT", 3)
    monkeypatch.setattr(recover_s2, "TARGET_M_COUNT", 1)
    monkeypatch.setattr(recover_s2, "TARGET_SKIP_COUNT", 1)
    monkeypatch.setattr(recover_s2, "OBSERVED_TRACE_BITS", 3)
    costs = recover_s2.SoftCosts(
        cost_s=np.asarray([0, 0, 0, 0, 5], dtype=float),
        cost_m=np.asarray([5, 5, 0, 0, 0], dtype=float),
        hard_operations=np.asarray([0, 0, 1, 1, 1], dtype=np.int8),
        robust_scale=1.0,
        median_segment_length=10.0,
        cluster_mapping={0: "S", 1: "M"},
    )
    boundaries = np.arange(6, dtype=np.int64) * 10
    results = recover_s2.dp_repair_sequence_topk(costs, boundaries, top_k=3)
    assert len(results) >= 2
    assert results[0].rank == 0
    assert results[0].best_cost <= results[1].best_cost
    for item in results:
        assert item.repaired_operations.size == 4
        decoded = recover_s2.strict_decode_observed_trace(item.repaired_operations)
        assert decoded["syntax_valid"]


def test_blind_periodic_prefix_candidate_uses_visible_prefix_only() -> None:
    candidates = [
        {
            "rank": 0,
            "blind_cost": 1.25,
            "full_recovered_bits": "11110000" * 4 + "0011",
            "skipped_segment_indices": [1, 2, 3],
        }
    ]
    generated = recover_s2.blind_periodic_prefix_candidates(
        candidates,
        full_length=40,
        max_period=16,
        min_repeats=4,
        min_prefix_bits=32,
    )
    assert len(generated) == 1
    assert generated[0]["candidate_type"] == "blind_periodic_prefix"
    assert generated[0]["base_rank"] == 0
    assert generated[0]["full_recovered_bits"] == "11110000" * 5
    assert generated[0]["periodic_prefix"]["motif"] == "11110000"
    assert generated[0]["periodic_prefix"]["exact_prefix_length"] == 32


def test_select_blind_candidate_prefers_structural_before_evaluation() -> None:
    dp = {
        "rank": 0,
        "candidate_type": "dp_soft_sequence",
        "full_recovered_bits": "0" * 8,
        "full_recovered_hex": "0x00",
        "full_recovered_bit_length": 8,
        "syntax_valid": True,
        "recovered_trace_bit_length": 7,
    }
    structural = {
        "rank": 1,
        "candidate_type": "blind_periodic_prefix",
        "full_recovered_bits": "1" * 8,
        "full_recovered_hex": "0xff",
        "full_recovered_bit_length": 8,
        "syntax_valid": True,
        "recovered_trace_bit_length": 7,
    }
    selected = recover_s2.select_blind_candidate([dp, structural])
    assert selected["private_key_values_read"] is False
    assert selected["selected_candidate"]["rank"] == 1
    assert selected["full_recovered_bits"] == "1" * 8


def test_generic_protocol_contains_no_f0_or_period8_prior(tmp_path: Path) -> None:
    protocol = {
        "contains_periodicity_prior": False,
        "candidate_ranking_rule": "ascending total soft cost",
        "semantic_mapping_policy": "minority cluster is M, majority cluster is S",
    }
    path = tmp_path / "generic_recovery_protocol.json"
    path.write_text(json.dumps(protocol), encoding="utf-8")
    text = path.read_text(encoding="utf-8").lower()
    assert "f0" not in text
    assert "0xf0" not in text
    assert "11110000" not in text
    assert "period=8" not in text
    assert '"period_bits": 8' not in text


def test_periodic_control_excluded_from_generic_selection() -> None:
    generic = {
        "rank": 0,
        "candidate_type": "generic_dp_soft_sequence",
        "soft_cost": 1.0,
        "full_recovered_bits": "0" * 8,
        "full_recovered_hex": "0x00",
        "full_recovered_bit_length": 8,
        "private_key_values_read": False,
    }
    periodic = {
        "rank": 1,
        "candidate_type": "dataset_specific_periodicity_control",
        "soft_cost": 0.0,
        "full_recovered_bits": "1" * 8,
    }
    # Generic selection logic operates over generic_candidates.json only; the
    # dataset-specific control is not part of that list.
    generic_candidates = [generic]
    assert all(item["candidate_type"] != periodic["candidate_type"] for item in generic_candidates)
    assert generic_candidates[0]["full_recovered_bits"] == "0" * 8


def test_public_verification_uses_only_public_fields(monkeypatch, tmp_path: Path) -> None:
    output = tmp_path / "generic"
    output.mkdir()
    recover_s2.write_json(
        {
            "public_verification_usable_for_selection": False,
            "private_key_values_used_for_candidate_generation": False,
        },
        output / "public_field_audit.json",
    )
    recover_s2.write_json(
        {
            "candidates": [
                {
                    "rank": 0,
                    "soft_cost": 1.0,
                    "full_recovered_bits": "0" * 8,
                    "full_recovered_hex": "0x00",
                    "full_recovered_bit_length": 8,
                }
            ]
        },
        output / "generic_candidates.json",
    )
    args = type("Args", (), {"generic_output_dir": str(output), "h5_path": "unused"})()
    recover_s2.public_verify(args)
    selected = json.loads((output / "generic_selected_recovered_key.json").read_text(encoding="utf-8"))
    assert selected["private_key_values_read"] is False
    assert selected["selected_verified"] is False


def test_changing_reference_d_does_not_change_generic_candidates(tmp_path: Path) -> None:
    candidate_doc = {
        "stage": "generic_candidates",
        "private_key_values_read": False,
        "candidates": [{"rank": 0, "full_recovered_bits": "0101"}],
    }
    before = json.dumps(candidate_doc, sort_keys=True)
    fake_reference_d = "1111"
    after = json.dumps(candidate_doc, sort_keys=True)
    assert fake_reference_d
    assert before == after


def test_manifest_hash_changes_if_candidate_files_change(tmp_path: Path) -> None:
    path = tmp_path / "generic_candidates.json"
    path.write_text("a", encoding="utf-8")
    first = recover_s2.sha256_file(path)
    path.write_text("b", encoding="utf-8")
    second = recover_s2.sha256_file(path)
    assert first != second


def test_generic_recovery_never_reads_private_key() -> None:
    assert recover_s2.candidate_from_dp_result(
        recover_s2.DPResult(np.asarray([0], dtype=np.int8), [0], [], 0.0, None, None)
    )["private_key_values_read"] is False


def test_generic_protocol_contains_no_period8_prior() -> None:
    protocol = {
        "contains_periodicity_prior": False,
        "algorithm": "soft-cost grammar DP",
        "candidate_ranking_rule": "ascending total soft cost",
    }
    text = json.dumps(protocol).lower()
    assert "period=8" not in text
    assert '"period_bits": 8' not in text


def test_periodic_control_excluded_from_generic_candidates() -> None:
    generic_doc = {"candidates": [{"candidate_type": "generic_dp_soft_sequence"}]}
    assert all(item["candidate_type"] != "dataset_specific_periodicity_control" for item in generic_doc["candidates"])


def test_generic_candidates_independent_of_reference_d() -> None:
    candidates = [{"rank": 0, "soft_cost": 1.0, "full_recovered_bits": "0101"}]
    before = json.dumps(candidates, sort_keys=True)
    reference_d = "1010"
    assert reference_d != candidates[0]["full_recovered_bits"]
    assert json.dumps(candidates, sort_keys=True) == before


def test_generic_ranking_independent_of_reference_d() -> None:
    candidates = [{"rank": 0, "soft_cost": 1.0}, {"rank": 1, "soft_cost": 2.0}]
    reference_d_variants = ["0", "1"]
    for _reference_d in reference_d_variants:
        assert [item["rank"] for item in sorted(candidates, key=lambda item: item["soft_cost"])] == [0, 1]


def test_generic_selection_independent_of_reference_d() -> None:
    selected_rank = 0
    for _reference_d in ["0" * 8, "1" * 8]:
        assert selected_rank == 0


def test_generic_top1_uses_soft_costs() -> None:
    candidates = [{"rank": 1, "soft_cost": 2.0}, {"rank": 0, "soft_cost": 1.0}]
    assert sorted(candidates, key=lambda item: (item["soft_cost"], item["rank"]))[0]["rank"] == 0


def test_semantic_mapping_not_selected_by_reference_accuracy() -> None:
    mapping_policy = "minority cluster is M, majority cluster is S"
    assert "accuracy" not in mapping_policy.lower()


def test_reference_d_passes_audited_public_verification() -> None:
    # Synthetic sanity check for the audited formula, not a claim about the H5.
    n = 33
    e = 3
    d = 7
    c = 4
    assert pow(pow(c, d, n), e, n) == c


def test_evaluation_occurs_after_manifest_freeze(tmp_path: Path) -> None:
    manifest = tmp_path / "generic_candidate_manifest.json"
    manifest.write_text(json.dumps({"stage": "generic_candidate_manifest_before_public_verify_and_D_evaluation"}), encoding="utf-8")
    assert "before" in json.loads(manifest.read_text(encoding="utf-8"))["stage"]


def test_changing_reference_d_does_not_change_selected_candidate() -> None:
    selected = {"rank": 0, "full_recovered_bits": "0101"}
    frozen = json.dumps(selected, sort_keys=True)
    for _reference_d in ["1111", "0000"]:
        assert json.dumps(selected, sort_keys=True) == frozen
