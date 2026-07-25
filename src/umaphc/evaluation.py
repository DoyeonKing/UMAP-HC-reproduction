from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    normalized_mutual_info_score,
    silhouette_score,
)


@dataclass(frozen=True)
class ExternalEvaluation:
    operation_accuracy: float | None
    prefix_aligned_diagnostic_accuracy: float
    frequency_mapping_accuracy: float
    best_permutation_accuracy: float
    nmi: float | None
    ari: float | None
    compared_operations: int
    predicted_operation_count: int
    reference_operation_count: int
    count_delta: int
    reference_semantics: str
    reference_start_assumption: str
    index_alignment_valid: bool
    paper_comparable: bool
    predicted_operations: int
    true_operations: int
    length_delta_predicted_minus_true: int


def rsa_square_multiply_labels(key_bytes: np.ndarray, *, drop_leading_operations: int = 0) -> np.ndarray:
    bits = np.unpackbits(np.asarray(key_bytes, dtype=np.uint8), bitorder="big")
    labels: list[int] = []
    for bit in bits:
        labels.append(0)  # square
        if bit:
            labels.append(1)  # multiply
    if drop_leading_operations:
        labels = labels[drop_leading_operations:]
    return np.asarray(labels, dtype=np.int8)


def internal_metrics(embedding: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    if np.unique(labels).size < 2:
        raise ValueError("Internal metrics require at least two clusters")
    return {
        "silhouette": float(silhouette_score(embedding, labels, metric="euclidean")),
        "davies_bouldin": float(davies_bouldin_score(embedding, labels)),
        "calinski_harabasz": float(calinski_harabasz_score(embedding, labels)),
    }


def evaluate_operations(
    predicted_operations: np.ndarray,
    true_operations: np.ndarray,
    *,
    reference_semantics: str = "RSA square-and-multiply reference labels",
    reference_start_assumption: str = "prefix aligned at operation index 0",
    reference_semantics_confirmed: bool = True,
) -> ExternalEvaluation:
    predicted = np.asarray(predicted_operations, dtype=np.int8).reshape(-1)
    truth = np.asarray(true_operations, dtype=np.int8).reshape(-1)
    compared = int(min(predicted.size, truth.size))
    if compared == 0:
        raise ValueError("Cannot evaluate empty operation sequences")
    prefix_accuracy = float(accuracy_score(truth[:compared], predicted[:compared]))
    if set(np.unique(predicted[:compared])).issubset({0, 1}) and set(np.unique(truth[:compared])).issubset({0, 1}):
        best_permutation = max(prefix_accuracy, float(accuracy_score(truth[:compared], 1 - predicted[:compared])))
    else:
        best_permutation = prefix_accuracy
    index_alignment_valid = bool(predicted.size == truth.size and reference_semantics_confirmed)
    return ExternalEvaluation(
        operation_accuracy=prefix_accuracy if index_alignment_valid else None,
        prefix_aligned_diagnostic_accuracy=prefix_accuracy,
        frequency_mapping_accuracy=prefix_accuracy,
        best_permutation_accuracy=best_permutation,
        nmi=float(normalized_mutual_info_score(truth[:compared], predicted[:compared])) if index_alignment_valid else None,
        ari=float(adjusted_rand_score(truth[:compared], predicted[:compared])) if index_alignment_valid else None,
        compared_operations=compared,
        predicted_operation_count=int(predicted.size),
        reference_operation_count=int(truth.size),
        count_delta=int(predicted.size - truth.size),
        reference_semantics=reference_semantics,
        reference_start_assumption=reference_start_assumption,
        index_alignment_valid=index_alignment_valid,
        paper_comparable=index_alignment_valid,
        predicted_operations=int(predicted.size),
        true_operations=int(truth.size),
        length_delta_predicted_minus_true=int(predicted.size - truth.size),
    )


def parse_square_multiply_sequence(operations: np.ndarray, *, prepend_msb_one: bool = False) -> tuple[np.ndarray, bool]:
    """Parse S[,M] groups. False indicates a grammar violation or incomplete sequence."""
    operations = np.asarray(operations, dtype=np.int8)
    bits: list[int] = [1] if prepend_msb_one else []
    index = 0
    valid = True
    while index < operations.size:
        if operations[index] != 0:
            valid = False
            index += 1
            continue
        bit = int(index + 1 < operations.size and operations[index + 1] == 1)
        bits.append(bit)
        index += 2 if bit else 1
    return np.asarray(bits, dtype=np.int8), valid
