from __future__ import annotations

from dataclasses import asdict, dataclass
from functools import lru_cache
from typing import Any

import numpy as np


SQUARE = 0
MULTIPLY = 1


@dataclass(frozen=True)
class MappingResult:
    name: str
    operations: np.ndarray
    mapping: dict[int, str]
    score: dict[str, Any]
    reads_private_key: bool = False


@dataclass(frozen=True)
class DecodeResult:
    mode: str
    recovered_key_bits: str
    recovered_key_hex: str
    recovered_key_length: int
    consumed_operations: int
    unconsumed_operations: int
    syntax_valid: bool
    invalid_positions: list[int]
    edit_distance: int
    insertions: int
    deletions: int
    substitutions: int
    uncertain_positions: list[int]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def bits_to_hex(bits: np.ndarray) -> str:
    values = np.asarray(bits, dtype=np.uint8).reshape(-1)
    if values.size == 0:
        return "0x"
    pad = (-values.size) % 4
    if pad:
        values = np.concatenate([values, np.zeros(pad, dtype=np.uint8)])
    text = "".join(str(int(bit)) for bit in values)
    return "0x" + "".join(f"{int(text[i:i+4], 2):x}" for i in range(0, len(text), 4))


def bits_to_string(bits: np.ndarray) -> str:
    return "".join(str(int(bit)) for bit in np.asarray(bits, dtype=np.uint8).reshape(-1))


def strict_square_multiply_decode(
    operations: np.ndarray,
    *,
    prepend_msb_one: bool = False,
    expected_bits: int | None = None,
) -> DecodeResult:
    """Strict left-to-right square-and-multiply parser.

    It accepts only S or S,M groups. An unexpected M is reported and skipped
    so that the decoder still returns the concrete bit prefix it could parse.
    """
    ops = np.asarray(operations, dtype=np.int8).reshape(-1)
    bits: list[int] = [1] if prepend_msb_one else []
    invalid: list[int] = []
    index = 0
    while index < ops.size:
        if expected_bits is not None and len(bits) >= expected_bits:
            break
        if ops[index] != SQUARE:
            invalid.append(index)
            index += 1
            continue
        if index + 1 < ops.size and ops[index + 1] == MULTIPLY:
            bits.append(1)
            index += 2
        else:
            bits.append(0)
            index += 1
    bit_array = np.asarray(bits[:expected_bits] if expected_bits else bits, dtype=np.uint8)
    syntax_valid = (
        len(invalid) == 0
        and (expected_bits is None or bit_array.size == expected_bits)
        and index == ops.size
    )
    return DecodeResult(
        mode="strict",
        recovered_key_bits=bits_to_string(bit_array),
        recovered_key_hex=bits_to_hex(bit_array),
        recovered_key_length=int(bit_array.size),
        consumed_operations=int(index),
        unconsumed_operations=int(ops.size - index),
        syntax_valid=syntax_valid,
        invalid_positions=invalid,
        edit_distance=len(invalid) + max(0, int(ops.size - index)),
        insertions=len(invalid) + max(0, int(ops.size - index)),
        deletions=0,
        substitutions=0,
        uncertain_positions=[],
    )


@lru_cache(maxsize=256)
def _edit_counts_cached(pattern: tuple[int, ...], observed_tuple: tuple[int, ...]) -> tuple[int, int, int, int]:
    observed = np.asarray(observed_tuple, dtype=np.int8)
    dp: list[list[tuple[int, int, int, int]]] = [
        [(0, 0, 0, 0)] * (observed.size + 1) for _ in range(len(pattern) + 1)
    ]
    for i in range(1, len(pattern) + 1):
        prev = dp[i - 1][0]
        dp[i][0] = (prev[0] + 1, prev[1], prev[2] + 1, prev[3])
    for j in range(1, observed.size + 1):
        prev = dp[0][j - 1]
        dp[0][j] = (prev[0] + 1, prev[1] + 1, prev[2], prev[3])
    for i, expected in enumerate(pattern, start=1):
        for j, value in enumerate(observed, start=1):
            delete_prev = dp[i - 1][j]
            insert_prev = dp[i][j - 1]
            subst_prev = dp[i - 1][j - 1]
            substitution = int(int(value) != expected)
            dp[i][j] = min(
                (delete_prev[0] + 1, delete_prev[1], delete_prev[2] + 1, delete_prev[3]),
                (insert_prev[0] + 1, insert_prev[1] + 1, insert_prev[2], insert_prev[3]),
                (
                    subst_prev[0] + substitution,
                    subst_prev[1],
                    subst_prev[2],
                    subst_prev[3] + substitution,
                ),
            )
    return dp[-1][-1]


def _edit_distance(pattern: tuple[int, ...], observed: np.ndarray) -> int:
    return _edit_counts_cached(pattern, tuple(int(value) for value in observed))[0]


def _edit_counts(pattern: tuple[int, ...], observed: np.ndarray) -> tuple[int, int, int, int]:
    return _edit_counts_cached(pattern, tuple(int(value) for value in observed))


def robust_square_multiply_decode(
    operations: np.ndarray,
    *,
    expected_bits: int,
    prepend_msb_one: bool = False,
    max_observed_per_bit: int = 4,
) -> DecodeResult:
    """Viterbi-style robust parser over legal RSA bit tokens.

    The decoder chooses a legal S/M sequence without reading the true key. A
    recovered bit 0 emits S; a recovered bit 1 emits S,M. Each bit may align
    to a short observed slice with insertion/deletion/substitution cost.
    """
    ops = np.asarray(operations, dtype=np.int8).reshape(-1)
    prefix = [1] if prepend_msb_one else []
    remaining_bits = expected_bits - len(prefix)
    if remaining_bits < 0:
        raise ValueError("expected_bits is shorter than the implicit prefix")
    n = ops.size
    inf = 10**9
    dp = np.full((remaining_bits + 1, n + 1), inf, dtype=np.int32)
    back: list[list[tuple[int, int, int] | None]] = [[None] * (n + 1) for _ in range(remaining_bits + 1)]
    dp[0, 0] = 0
    tokens = [(0, (SQUARE,)), (1, (SQUARE, MULTIPLY))]
    for bit_index in range(remaining_bits):
        for pos in range(n + 1):
            base = int(dp[bit_index, pos])
            if base >= inf:
                continue
            max_end = min(n, pos + max_observed_per_bit)
            for bit, pattern in tokens:
                for end in range(pos, max_end + 1):
                    cost = _edit_distance(pattern, ops[pos:end])
                    candidate = base + cost
                    if candidate < dp[bit_index + 1, end]:
                        dp[bit_index + 1, end] = candidate
                        back[bit_index + 1][end] = (pos, bit, cost)
    best_pos = min(range(n + 1), key=lambda pos: int(dp[remaining_bits, pos]) + (n - pos))
    best_cost = int(dp[remaining_bits, best_pos]) + (n - best_pos)
    bits_rev: list[int] = []
    uncertain: list[int] = []
    insertions = n - best_pos
    deletions = 0
    substitutions = 0
    pos = best_pos
    for bit_index in range(remaining_bits, 0, -1):
        previous = back[bit_index][pos]
        if previous is None:
            raise RuntimeError("Robust decoder traceback failed")
        prev_pos, bit, cost = previous
        bits_rev.append(bit)
        if cost:
            uncertain.append(len(prefix) + bit_index - 1)
        _, ins, dele, sub = _edit_counts((SQUARE,) if bit == 0 else (SQUARE, MULTIPLY), ops[prev_pos:pos])
        insertions += ins
        deletions += dele
        substitutions += sub
        pos = prev_pos
    bit_array = np.asarray(prefix + list(reversed(bits_rev)), dtype=np.uint8)
    return DecodeResult(
        mode="robust_viterbi",
        recovered_key_bits=bits_to_string(bit_array),
        recovered_key_hex=bits_to_hex(bit_array),
        recovered_key_length=int(bit_array.size),
        consumed_operations=int(best_pos),
        unconsumed_operations=int(n - best_pos),
        syntax_valid=best_cost == 0,
        invalid_positions=[],
        edit_distance=best_cost,
        insertions=int(insertions),
        deletions=int(deletions),
        substitutions=int(substitutions),
        uncertain_positions=sorted(uncertain),
    )


def map_clusters_minority(cluster_labels: np.ndarray) -> MappingResult:
    values, counts = np.unique(cluster_labels, return_counts=True)
    if values.size != 2:
        raise ValueError("RSA S/M mapping requires exactly two clusters")
    multiply_cluster = int(values[int(np.argmin(counts))])
    operations = (np.asarray(cluster_labels) == multiply_cluster).astype(np.int8)
    mapping = {int(value): ("M" if int(value) == multiply_cluster else "S") for value in values}
    return MappingResult(
        name="minority_statistical",
        operations=operations,
        mapping=mapping,
        score={"cluster_sizes": {int(v): int(c) for v, c in zip(values, counts)}},
        reads_private_key=False,
    )


def map_clusters_by_rsa_grammar(
    cluster_labels: np.ndarray,
    *,
    expected_bits: int,
    prepend_msb_one: bool = False,
    max_observed_per_bit: int = 4,
) -> MappingResult:
    values = np.unique(cluster_labels)
    if values.size != 2:
        raise ValueError("RSA grammar mapping requires exactly two clusters")
    candidates = []
    for square_cluster in values:
        operations = (np.asarray(cluster_labels) != square_cluster).astype(np.int8)
        strict = strict_square_multiply_decode(
            operations, prepend_msb_one=prepend_msb_one, expected_bits=expected_bits
        )
        robust = robust_square_multiply_decode(
            operations,
            prepend_msb_one=prepend_msb_one,
            expected_bits=expected_bits,
            max_observed_per_bit=max_observed_per_bit,
        )
        candidates.append((strict, robust, int(square_cluster), operations))
    strict, robust, square_cluster, operations = min(
        candidates,
        key=lambda item: (
            item[1].edit_distance,
            len(item[0].invalid_positions),
            abs(item[1].unconsumed_operations),
        ),
    )
    mapping = {
        int(value): ("S" if int(value) == square_cluster else "M")
        for value in values
    }
    return MappingResult(
        name="unsupervised_rsa_grammar",
        operations=operations,
        mapping=mapping,
        score={
            "strict": strict.to_dict(),
            "robust": robust.to_dict(),
            "selection": "minimum robust edit distance, then fewer strict invalid positions",
        },
        reads_private_key=False,
    )


def map_clusters_oracle(cluster_labels: np.ndarray, true_operations: np.ndarray) -> MappingResult:
    values = np.unique(cluster_labels)
    if values.size != 2:
        raise ValueError("Oracle mapping requires exactly two clusters")
    truth = np.asarray(true_operations, dtype=np.int8)
    best = None
    for square_cluster in values:
        operations = (np.asarray(cluster_labels) != square_cluster).astype(np.int8)
        compared = min(operations.size, truth.size)
        accuracy = float(np.mean(operations[:compared] == truth[:compared])) if compared else 0.0
        candidate = (accuracy, int(square_cluster), operations)
        if best is None or candidate[0] > best[0]:
            best = candidate
    assert best is not None
    accuracy, square_cluster, operations = best
    mapping = {
        int(value): ("S" if int(value) == square_cluster else "M")
        for value in values
    }
    return MappingResult(
        name="oracle_posthoc",
        operations=operations,
        mapping=mapping,
        score={"operation_accuracy": accuracy},
        reads_private_key=True,
    )


def compare_key_bits(recovered_bits: str, true_bits: np.ndarray) -> dict[str, Any]:
    recovered = np.fromiter((int(char) for char in recovered_bits), dtype=np.uint8)
    truth = np.asarray(true_bits, dtype=np.uint8).reshape(-1)
    compared = int(min(recovered.size, truth.size))
    matches = recovered[:compared] == truth[:compared] if compared else np.asarray([], dtype=bool)
    first_error = None
    for index, ok in enumerate(matches):
        if not bool(ok):
            first_error = int(index)
            break
    prefix = 0
    for ok in matches:
        if not bool(ok):
            break
        prefix += 1
    return {
        "recovered_key_length": int(recovered.size),
        "true_key_length": int(truth.size),
        "compared_bits": compared,
        "bit_accuracy_prefix_aligned": float(matches.mean()) if compared else 0.0,
        "complete_key_exact": bool(recovered.size == truth.size and np.array_equal(recovered, truth)),
        "first_error_bit": first_error,
        "correct_prefix_length": int(prefix),
        "length_delta_recovered_minus_true": int(recovered.size - truth.size),
    }
