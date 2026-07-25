from __future__ import annotations

import os
import uuid
from pathlib import Path

import h5py
import numpy as np
import pytest
import yaml

import umaphc.segmentation as segmentation_module
from umaphc.clustering import minority_operation_mapping
from umaphc.config import load_config, validate_config
from umaphc.evaluation import evaluate_operations, rsa_square_multiply_labels
from umaphc.experiment import evaluate_run_from_saved_config, run_experiment, run_fixed_block_control
from umaphc.features import extract_aligned_segments, prepared_fixed_length_segments
from umaphc.io import load_private_key_for_evaluation
from umaphc.recovery import (
    map_clusters_by_rsa_grammar,
    robust_square_multiply_decode,
    strict_square_multiply_decode,
)
from umaphc.segmentation import (
    _left_transition_scores_from_prefix,
    _prefix_sum,
    _transition_scores_from_prefix,
    equidistant_segmentation,
    refine_boundary,
    segment_from_config,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TEST_ROOT = PROJECT_ROOT / "tmp" / "tests"


def _case_root() -> Path:
    root = TEST_ROOT / f"case-{uuid.uuid4().hex}" / "UMAP-HC-reproduction"
    root.mkdir(parents=True, exist_ok=False)
    return root


def _write_synthetic_h5(path: Path, *, segment_count: int = 6, segment_len: int = 10) -> np.ndarray:
    square = np.linspace(0.0, 1.0, segment_len)
    multiply = np.linspace(2.0, 3.0, segment_len)
    labels = np.asarray([0, 0, 0, 0, 1, 1], dtype=np.int8)[:segment_count]
    segments = []
    for index, label in enumerate(labels):
        base = square if label == 0 else multiply
        segments.append(base + index * 0.01)
    trace = np.concatenate(segments).astype(np.float64)
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as handle:
        traces = handle.create_group("traces")
        traces.create_dataset("trace", data=trace.reshape(-1, 1))
        metadata = handle.create_group("metadata")
        metadata.create_dataset("D", data=np.full(128, 0xF0, dtype=np.uint8))
    return trace


def _write_key_only_h5(path: Path, key: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as handle:
        traces = handle.create_group("traces")
        traces.create_dataset("trace_a", data=np.arange(32, dtype=np.float64))
        traces.create_dataset("trace_b", data=np.arange(64, dtype=np.float64))
        metadata = handle.create_group("metadata")
        metadata.create_dataset("D", data=np.asarray(key, dtype=np.uint8))


def _continuous_gap_trace(operation_count: int = 4, *, preamble: int = 40, gap: int = 20, operation: int = 40) -> np.ndarray:
    pieces = [np.ones(preamble, dtype=np.float64)]
    for index in range(operation_count):
        pieces.append(np.zeros(gap, dtype=np.float64))
        pieces.append(np.full(operation, 1.0 + 0.1 * (index % 2), dtype=np.float64))
    pieces.append(np.zeros(gap + 20, dtype=np.float64))
    return np.concatenate(pieces)


def _base_config(root: Path, h5_path: Path) -> dict:
    return {
        "project": {
            "root": str(root),
            "results_dir": str(root / "results" / "runs"),
            "checkpoints_dir": str(root / "checkpoints"),
        },
        "data": {
            "h5_path": str(h5_path),
            "trace_dataset": "/traces/trace",
            "private_key_dataset": "/metadata/D",
            "trace_role": "original",
            "expected_operation_count": 6,
        },
        "preprocess": {"smoothing_window": 1, "center": False, "scale": False},
        "segmentation": {
            "method": "equidistant",
            "expected_count": 6,
            "rough": {
                "smoothing_window": 3,
                "peak_distance": 5,
                "prominence": None,
                "polarity": "absolute",
            },
            "fine": {"left_range": 5, "right_range": 5, "window_size": 2},
            "alignment": {"method": "crop", "target": 10},
        },
        "embedding": {
            "method": "pca",
            "n_components": 2,
            "n_neighbors": 2,
            "min_dist": 0.1,
            "metric": "euclidean",
            "random_state": 0,
            "epochs": 10,
        },
        "clustering": {
            "method": "hierarchical",
            "n_clusters": 2,
            "linkage": "average",
            "metric": "euclidean",
        },
        "evaluation": {"drop_leading_operations": 0},
        "recovery": {"expected_key_bits": 4, "prepend_msb_one": False},
        "runtime": {"seeds": [0]},
    }


def test_config_requires_absolute_h5_and_project_boundary() -> None:
    root = _case_root()
    valid = _base_config(root, root / "data" / "tiny.h5")
    validate_config(valid)

    relative_h5 = _base_config(root, root / "data" / "tiny.h5")
    relative_h5["data"]["h5_path"] = "data/tiny.h5"
    with pytest.raises(ValueError, match="absolute"):
        validate_config(relative_h5)

    wrong_root = _base_config(root, root / "data" / "tiny.h5")
    wrong_root["project"]["root"] = str(root.parent / "wrong")
    with pytest.raises(ValueError, match="isolated project root"):
        validate_config(wrong_root)


def test_load_config_round_trips_absolute_paths() -> None:
    root = _case_root()
    config = _base_config(root, root / "data" / "tiny.h5")
    config_path = root / "config.yaml"
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8", newline="\n")

    loaded = load_config(config_path)

    assert Path(loaded["data"]["h5_path"]).is_absolute()
    assert loaded["_config_path"] == str(config_path.resolve())


def test_private_key_access_is_gated() -> None:
    root = _case_root()
    h5_path = root / "data" / "tiny.h5"
    _write_synthetic_h5(h5_path)

    with pytest.raises(PermissionError):
        load_private_key_for_evaluation(h5_path, "/metadata/D")

    key = load_private_key_for_evaluation(h5_path, "/metadata/D", allow=True)
    assert key.shape == (128,)
    assert np.all(key == 0xF0)


def test_equidistant_segmentation_boundaries() -> None:
    result = equidistant_segmentation(100, 4)

    assert result.method == "equidistant"
    assert result.boundaries.tolist() == [0, 25, 50, 75, 100]
    assert result.lengths.tolist() == [25, 25, 25, 25]


def test_fine_boundary_refinement_on_synthetic_transition() -> None:
    trace = np.concatenate([np.ones(40), np.zeros(20), np.ones(40)]).astype(np.float64)

    midpoint, left, right = refine_boundary(trace, 50, left_range=20, right_range=20, window_size=3)

    assert 38 <= left <= 42
    assert 58 <= right <= 62
    assert 48 <= midpoint <= 52


def test_fine_boundary_refinement_handles_clamped_peak_window() -> None:
    trace = np.linspace(0.0, 1.0, 20)

    midpoint, left, right = refine_boundary(trace, 1, left_range=10, right_range=10, window_size=4)

    assert 3 <= left <= midpoint <= right <= 11


def test_fine_boundary_prefix_sum_matches_direct_window_means_and_boundaries() -> None:
    trace = np.concatenate([np.ones(40), np.zeros(20), np.ones(40)]).astype(np.float64)
    peak = 50
    window = 3
    left_range = 20
    right_range = 20
    prefix = _prefix_sum(trace)
    beta_positions = np.arange(max(window - 1, peak - left_range), min(trace.size - window - 1, peak) + 1)
    alpha_positions = np.arange(max(window, peak), min(trace.size - window, peak + right_range) + 1)

    right_scores = _transition_scores_from_prefix(prefix, alpha_positions, window)
    left_scores = _left_transition_scores_from_prefix(prefix, beta_positions, window)
    direct_right = np.asarray(
        [trace[pos : pos + window].mean() - trace[pos - window : pos].mean() for pos in alpha_positions]
    )
    direct_left = np.asarray(
        [trace[pos - window + 1 : pos + 1].mean() - trace[pos + 1 : pos + window + 1].mean() for pos in beta_positions]
    )
    optimized = refine_boundary(trace, peak, left_range=left_range, right_range=right_range, window_size=window, prefix=prefix)
    direct = refine_boundary(trace, peak, left_range=left_range, right_range=right_range, window_size=window)

    np.testing.assert_allclose(right_scores, direct_right)
    np.testing.assert_allclose(left_scores, direct_left)
    assert optimized == direct


def test_paper_sliding_computes_whole_trace_prefix_sum_once(monkeypatch: pytest.MonkeyPatch) -> None:
    trace = _continuous_gap_trace(operation_count=5)
    calls = 0
    real_prefix_sum = segmentation_module._prefix_sum

    def counted_prefix_sum(values: np.ndarray) -> np.ndarray:
        nonlocal calls
        calls += 1
        return real_prefix_sum(values)

    monkeypatch.setattr(segmentation_module, "_prefix_sum", counted_prefix_sum)

    result = segment_from_config(
        trace,
        {
            "method": "paper_sliding",
            "expected_count": None,
            "rough": {
                "smoothing_window": 1,
                "peak_distance": 45,
                "prominence": 0.5,
                "height": -0.05,
                "height_quantile": None,
                "polarity": "negative",
                "selection": "all_candidates",
            },
            "fine": {"left_range": 15, "right_range": 15, "window_size": 3},
            "alignment": {"method": "paper_append_next", "target": "max"},
        },
    )

    assert result.rough_positions.size == 5
    assert calls == 1
    assert result.diagnostics["fine_prefix_sum_policy"] == "computed once per full trace before Eq.(11)-(15) refinement"


def test_paper_sliding_segments_continuous_synthetic_operations() -> None:
    trace = _continuous_gap_trace(operation_count=4)
    config = {
        "method": "paper_sliding",
        "expected_count": None,
        "rough": {
            "smoothing_window": 1,
            "peak_distance": 45,
            "prominence": 0.5,
            "height": -0.05,
            "height_quantile": None,
            "polarity": "negative",
            "selection": "all_candidates",
        },
        "fine": {"left_range": 15, "right_range": 15, "window_size": 3},
        "alignment": {"method": "paper_append_next", "target": "max"},
    }

    result = segment_from_config(trace, config)

    assert result.rough_positions.size == 4
    assert result.lengths.size == 4
    assert result.boundaries.size == result.lengths.size + 1
    assert 55 <= result.boundaries[0] <= 65
    assert result.boundaries[-1] <= trace.size
    for index, detail in enumerate(result.fine_details):
        assert detail["s_i"] == int(round((detail["beta_previous"] + detail["alpha_i"]) / 2.0))
        assert detail["segment_start"] == int(result.boundaries[index])
        assert detail["segment_end"] == int(result.boundaries[index + 1])


def test_paper_sliding_lambda_alpha_beta_s_indices_are_recorded_consistently() -> None:
    trace = _continuous_gap_trace(operation_count=3)
    result = segment_from_config(
        trace,
        {
            "method": "paper_sliding",
            "expected_count": None,
            "rough": {
                "smoothing_window": 1,
                "peak_distance": 45,
                "prominence": 0.5,
                "height": -0.05,
                "height_quantile": None,
                "polarity": "negative",
                "selection": "all_candidates",
            },
            "fine": {"left_range": 15, "right_range": 15, "window_size": 3},
            "alignment": {"method": "paper_append_next", "target": "max"},
        },
    )

    assert [detail["lambda_i"] for detail in result.fine_details] == result.rough_positions.tolist()
    for detail in result.fine_details:
        assert detail["beta_previous"] <= detail["s_i"] <= detail["alpha_i"]


def test_paper_append_next_alignment_extends_from_following_trace() -> None:
    trace = np.arange(10, dtype=np.float64)
    boundaries = np.asarray([0, 3, 10], dtype=np.int64)

    matrix, metadata = extract_aligned_segments(trace, boundaries, method="paper_append_next", target=5)

    assert matrix.tolist() == [[0, 1, 2, 3, 4], [3, 4, 5, 6, 7]]
    assert metadata["alignment"] == "paper_append_next"


def test_paper_append_next_rejects_final_segment_without_following_samples() -> None:
    trace = np.arange(6, dtype=np.float64)
    boundaries = np.asarray([0, 4, 6], dtype=np.int64)

    with pytest.raises(ValueError, match="cannot reach"):
        extract_aligned_segments(trace, boundaries, method="paper_append_next", target=4)


def test_alignment_rejects_unsafe_max_target_length() -> None:
    trace = np.arange(100, dtype=np.float64)
    boundaries = np.asarray([0, 10, 100], dtype=np.int64)

    with pytest.raises(ValueError, match="safety limit"):
        extract_aligned_segments(trace, boundaries, target="max", max_target_length=50)


def test_center_crop_alignment_uses_segment_center() -> None:
    trace = np.arange(12, dtype=np.float64)
    boundaries = np.asarray([0, 6, 12], dtype=np.int64)

    matrix, metadata = extract_aligned_segments(trace, boundaries, method="center_crop", target=4)

    assert matrix.tolist() == [[1, 2, 3, 4], [7, 8, 9, 10]]
    assert metadata["alignment"] == "center_crop"


def test_rsa_labels_for_all_f0_key_match_expected_operation_count() -> None:
    key = np.full(128, 0xF0, dtype=np.uint8)

    full = rsa_square_multiply_labels(key, drop_leading_operations=0)
    dropped = rsa_square_multiply_labels(key, drop_leading_operations=2)

    assert full.shape == (1536,)
    assert full[:12].tolist() == [0, 1, 0, 1, 0, 1, 0, 1, 0, 0, 0, 0]
    assert dropped.shape == (1534,)


def test_rsa_f0_byte_sequence_round_trips_without_implicit_msb() -> None:
    key = np.asarray([0xF0], dtype=np.uint8)
    operations = rsa_square_multiply_labels(key)

    decoded = strict_square_multiply_decode(operations, expected_bits=8, prepend_msb_one=False)

    assert operations.tolist() == [0, 1, 0, 1, 0, 1, 0, 1, 0, 0, 0, 0]
    assert decoded.syntax_valid
    assert decoded.recovered_key_bits == "11110000"
    assert decoded.recovered_key_hex == "0xf0"


def test_strict_rsa_decode_round_trips_manual_sequence() -> None:
    operations = np.asarray([0, 1, 0, 0, 1], dtype=np.int8)

    decoded = strict_square_multiply_decode(operations, expected_bits=3)

    assert decoded.syntax_valid
    assert decoded.recovered_key_bits == "101"
    assert decoded.consumed_operations == 5
    assert decoded.recovered_key_hex == "0xa"


def test_msb_implicit_decode_is_explicit_compatibility_mode_only() -> None:
    operations = np.asarray([0, 0, 1, 0, 0, 1], dtype=np.int8)

    decoded = strict_square_multiply_decode(operations, expected_bits=5, prepend_msb_one=True)

    assert decoded.syntax_valid
    assert decoded.recovered_key_bits == "10101"


def test_grammar_mapping_handles_flipped_cluster_labels() -> None:
    operations = np.asarray([0, 1, 0, 0, 1], dtype=np.int8)
    flipped_clusters = 1 - operations

    mapped = map_clusters_by_rsa_grammar(flipped_clusters, expected_bits=3)

    assert mapped.operations.tolist() == operations.tolist()
    assert mapped.score["robust"]["recovered_key_bits"] == "101"


def test_robust_rsa_decode_handles_one_misclassification() -> None:
    noisy = np.asarray([0, 0, 0, 0, 0, 1], dtype=np.int8)

    decoded = robust_square_multiply_decode(noisy, expected_bits=4)

    assert decoded.recovered_key_length == 4
    assert decoded.edit_distance >= 1
    assert decoded.insertions + decoded.deletions + decoded.substitutions == decoded.edit_distance
    assert decoded.uncertain_positions


def test_robust_rsa_decode_handles_one_missing_operation() -> None:
    missing_square_before_multiply = np.asarray([0, 1, 1, 0, 1], dtype=np.int8)

    decoded = robust_square_multiply_decode(missing_square_before_multiply, expected_bits=4)

    assert decoded.recovered_key_length == 4
    assert decoded.consumed_operations <= missing_square_before_multiply.size
    assert decoded.edit_distance >= 1
    assert decoded.insertions + decoded.deletions + decoded.substitutions == decoded.edit_distance


def test_strict_rsa_decode_reports_illegal_sequence() -> None:
    illegal = np.asarray([1, 1, 0], dtype=np.int8)

    decoded = strict_square_multiply_decode(illegal, expected_bits=2)

    assert not decoded.syntax_valid
    assert decoded.invalid_positions == [0, 1]


def test_strict_rsa_decode_rejects_unconsumed_tail_after_expected_bits() -> None:
    operations = np.asarray([0, 1, 0, 0], dtype=np.int8)

    decoded = strict_square_multiply_decode(operations, expected_bits=2)

    assert decoded.recovered_key_bits == "10"
    assert decoded.unconsumed_operations == 1
    assert not decoded.syntax_valid


def test_minority_cluster_maps_to_multiply() -> None:
    mapped = minority_operation_mapping(np.asarray([0, 0, 0, 1, 0]))

    assert mapped.tolist() == [0, 0, 0, 1, 0]


def test_equal_cluster_sizes_leave_sm_mapping_unresolved() -> None:
    with pytest.raises(ValueError, match="unequal sizes"):
        minority_operation_mapping(np.asarray([0, 0, 1, 1]))


def test_external_evaluation_reports_shape_mismatch_without_failing() -> None:
    result = evaluate_operations(np.asarray([0, 1]), np.asarray([0, 1, 0]))

    assert result.compared_operations == 2
    assert result.predicted_operations == 2
    assert result.true_operations == 3
    assert result.length_delta_predicted_minus_true == -1
    assert result.predicted_operation_count == 2
    assert result.reference_operation_count == 3
    assert result.count_delta == -1
    assert result.prefix_aligned_diagnostic_accuracy == 1.0
    assert result.operation_accuracy is None
    assert not result.paper_comparable
    assert not result.index_alignment_valid


def test_external_evaluation_equal_counts_can_be_paper_comparable() -> None:
    result = evaluate_operations(np.asarray([0, 1, 0]), np.asarray([0, 1, 1]))

    assert result.paper_comparable
    assert result.index_alignment_valid
    assert result.operation_accuracy == pytest.approx(2 / 3)
    assert result.best_permutation_accuracy == pytest.approx(2 / 3)


def test_external_evaluation_equal_counts_but_uncertain_start_is_not_paper_comparable() -> None:
    result = evaluate_operations(
        np.asarray([0, 1, 0]),
        np.asarray([0, 1, 1]),
        reference_semantics_confirmed=False,
    )

    assert result.operation_accuracy is None
    assert result.prefix_aligned_diagnostic_accuracy == pytest.approx(2 / 3)
    assert not result.paper_comparable
    assert not result.index_alignment_valid


def test_prepared_fixed_length_segments_is_disabled_for_continuous_trace() -> None:
    trace = np.arange(12, dtype=np.float64)

    with pytest.raises(ValueError, match="continuous trace"):
        prepared_fixed_length_segments(trace, expected_count=3, expected_length=4)


def test_fixed_block_control_is_disabled() -> None:
    root = _case_root()
    h5_path = root / "data" / "tiny.h5"
    config = _base_config(root, h5_path)

    with pytest.raises(RuntimeError, match="fixed-block-control is disabled"):
        run_fixed_block_control(config, operation_count=4, row_length=4)


def test_evaluation_uses_saved_source_specific_run_config() -> None:
    root = _case_root()
    h5_path = root / "data" / "key.h5"
    _write_key_only_h5(h5_path, np.asarray([0xF0], dtype=np.uint8))
    run_dir = root / "results" / "runs" / "manual"
    run_dir.mkdir(parents=True)
    saved_config = _base_config(root, h5_path)
    saved_config["data"]["trace_dataset"] = "/traces/trace_b"
    saved_config["data"]["trace_role"] = "source_b"
    saved_config["evaluation"]["drop_leading_operations"] = 2
    saved_config["evaluation"]["reference_semantics_confirmed"] = True
    saved_config["trace_reference"] = {
        "source_b": {"leading_operations_removed": 2, "reference_operation_count": 10, "reference_operation_count_confirmed": True}
    }
    saved_config["reference_generation"] = {
        "byte_order_confirmed": True,
        "bit_order_confirmed": True,
        "exponent_scan_direction_confirmed": True,
    }
    saved_config["recovery"]["expected_key_bits"] = 8
    (run_dir / "config.yaml").write_text(yaml.safe_dump(saved_config, sort_keys=False), encoding="utf-8", newline="\n")
    expected = rsa_square_multiply_labels(np.asarray([0xF0], dtype=np.uint8), drop_leading_operations=2)
    np.save(run_dir / "predicted_operations.npy", expected)

    result = evaluate_run_from_saved_config(run_dir)

    assert result["trace_dataset"] == "/traces/trace_b"
    assert result["trace_role"] == "source_b"
    assert result["reference_operation_count"] == 10
    assert result["predicted_operation_count"] == 10
    assert result["paper_comparable"]
    assert result["operation_accuracy"] == 1.0
    assert "drop_leading_operations=2" in result["reference_start_assumption"]


def test_minimal_synthetic_pca_hc_pipeline() -> None:
    root = _case_root()
    h5_path = root / "data" / "tiny.h5"
    _write_synthetic_h5(h5_path)
    config = _base_config(root, h5_path)

    run_dir = run_experiment(config, seed=0, notes="pytest synthetic PCA/HC")

    assert (run_dir / "predicted_operations.npy").exists()
    assert (run_dir / "metrics_internal.json").exists()
    assert (run_dir / "prediction_manifest.json").exists()
    assert (run_dir / "h5_audit_prediction.json").exists()
    segmentation_diag = yaml.safe_load((run_dir / "segmentation_diagnostics.json").read_text(encoding="utf-8"))
    h5_audit = yaml.safe_load((run_dir / "h5_audit_prediction.json").read_text(encoding="utf-8"))
    manifest = yaml.safe_load((run_dir / "prediction_manifest.json").read_text(encoding="utf-8"))
    assert segmentation_diag["reference_operation_count_read_during_prediction"] is False
    assert segmentation_diag["detected_minus_reference"] is None
    assert h5_audit["d_value_read"] is False
    assert h5_audit["fixed_reshape"] is False
    assert h5_audit["transpose"] is False
    assert manifest["locked_rerun_name"] == "label-isolated locked rerun"
    assert "predicted_operations.npy" in manifest["files"]
    assert (root / "results" / "manifest.csv").exists()


def test_minimal_synthetic_umap_hc_pipeline() -> None:
    root = _case_root()
    h5_path = root / "data" / "tiny.h5"
    _write_synthetic_h5(h5_path)
    config = _base_config(root, h5_path)
    config["embedding"]["method"] = "umap"
    os.environ.setdefault("NUMBA_CACHE_DIR", str(PROJECT_ROOT / "artifacts" / "cache" / "numba"))

    run_dir = run_experiment(config, seed=0, notes="pytest synthetic UMAP/HC")
    embedding = np.load(run_dir / "embedding.npy")

    assert embedding.shape == (6, 2)
    assert (run_dir / "predicted_operations.npy").exists()
