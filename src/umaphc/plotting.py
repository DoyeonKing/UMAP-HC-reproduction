from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.cluster.hierarchy import dendrogram


def plot_trace(trace: np.ndarray, output: str | Path, *, start: int = 0, stop: int | None = None, title: str = "Power trace") -> None:
    stop = trace.size if stop is None else min(int(stop), trace.size)
    start = max(0, int(start))
    if start >= stop:
        raise ValueError("Invalid plotting interval")
    fig, ax = plt.subplots(figsize=(12, 4))
    x = np.arange(start, stop)
    ax.plot(x, trace[start:stop], linewidth=0.6)
    ax.set(title=title, xlabel="Sample index", ylabel="Amplitude")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)


def plot_segmentation(trace: np.ndarray, boundaries: np.ndarray, output: str | Path, *, max_points: int = 100_000) -> None:
    step = max(1, trace.size // max_points)
    fig, ax = plt.subplots(figsize=(14, 4))
    x = np.arange(0, trace.size, step)
    ax.plot(x, trace[::step], linewidth=0.6, color="#234a73")
    for boundary in boundaries[1:-1]:
        ax.axvline(boundary, linewidth=0.25, alpha=0.2, color="#c0392b")
    ax.set(title=f"Segmentation ({len(boundaries)-1} segments)", xlabel="Sample index", ylabel="Amplitude")
    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)


def plot_length_distribution(lengths: np.ndarray, output: str | Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(lengths, bins=min(60, max(10, int(np.sqrt(lengths.size)))), color="#3478a4", edgecolor="white")
    ax.set(title="Segment length distribution", xlabel="Samples", ylabel="Count")
    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)


def plot_embedding(embedding: np.ndarray, labels: np.ndarray, output: str | Path, *, title: str) -> None:
    if embedding.shape[1] < 2:
        raise ValueError("Embedding plot requires at least two dimensions")
    fig, ax = plt.subplots(figsize=(6, 5))
    scatter = ax.scatter(embedding[:, 0], embedding[:, 1], c=labels, s=12, cmap="Set1", alpha=0.8)
    ax.set(title=title, xlabel="Component 1", ylabel="Component 2")
    ax.legend(*scatter.legend_elements(), title="Cluster", loc="best")
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def plot_dendrogram(linkage_matrix: np.ndarray | None, output: str | Path) -> None:
    if linkage_matrix is None:
        return
    fig, ax = plt.subplots(figsize=(12, 5))
    dendrogram(linkage_matrix, ax=ax, no_labels=True, color_threshold=None)
    ax.set(title="Agglomerative hierarchical clustering dendrogram", xlabel="Operation segments", ylabel="Distance")
    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)


def plot_operation_sequence(operations: np.ndarray, output: str | Path, *, title: str) -> None:
    values = np.asarray(operations, dtype=np.int8).reshape(-1)
    fig, ax = plt.subplots(figsize=(14, 2.5))
    ax.imshow(values.reshape(1, -1), aspect="auto", interpolation="nearest", cmap="Set1", vmin=0, vmax=1)
    ax.set(title=title, xlabel="Operation index", yticks=[])
    ax.set_xticks(np.linspace(0, max(0, values.size - 1), min(10, max(1, values.size))).astype(int))
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def plot_key_bit_comparison(recovered_bits: str, true_bits: np.ndarray, output: str | Path, *, title: str) -> None:
    recovered = np.fromiter((int(char) for char in recovered_bits), dtype=np.int8)
    truth = np.asarray(true_bits, dtype=np.int8).reshape(-1)
    compared = min(recovered.size, truth.size)
    if compared == 0:
        return
    correct = (recovered[:compared] == truth[:compared]).astype(np.int8)
    fig, ax = plt.subplots(figsize=(14, 2.5))
    ax.imshow(correct.reshape(1, -1), aspect="auto", interpolation="nearest", cmap="RdYlGn", vmin=0, vmax=1)
    ax.set(title=title, xlabel="Bit index", yticks=[])
    ax.set_xticks(np.linspace(0, compared - 1, min(10, compared)).astype(int))
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def plot_metrics_bar(labels: list[str], values: list[float], output: str | Path, *, title: str, ylabel: str) -> None:
    fig, ax = plt.subplots(figsize=(max(7, len(labels) * 1.2), 4))
    ax.bar(np.arange(len(labels)), values, color="#3b7ea1")
    ax.set(title=title, ylabel=ylabel, xticks=np.arange(len(labels)), xticklabels=labels)
    ax.tick_params(axis="x", rotation=30)
    ax.set_ylim(0, max(1.0, max(values) * 1.1 if values else 1.0))
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def plot_segment_overlays(
    segments: np.ndarray,
    labels: np.ndarray,
    output: str | Path,
    *,
    title: str,
    per_label: int = 20,
) -> None:
    fig, ax = plt.subplots(figsize=(10, 5))
    for label in np.unique(labels):
        chosen = np.flatnonzero(labels == label)[:per_label]
        for index in chosen:
            ax.plot(segments[index], linewidth=0.6, alpha=0.3, label=f"op {int(label)}" if index == chosen[0] else None)
    ax.set(title=title, xlabel="Aligned sample index", ylabel="Amplitude")
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def plot_fixed_block_overlay(
    matrix: np.ndarray,
    output: str | Path,
    *,
    title: str = "Fixed-block row overlay",
    max_rows: int = 80,
) -> None:
    rows = np.asarray(matrix, dtype=np.float64)
    chosen = np.linspace(0, rows.shape[0] - 1, min(max_rows, rows.shape[0])).astype(int)
    fig, ax = plt.subplots(figsize=(10, 5))
    for index in chosen:
        ax.plot(rows[index], linewidth=0.45, alpha=0.16, color="#2c7fb8")
    ax.plot(np.median(rows, axis=0), linewidth=1.4, color="#d95f0e", label="median row")
    ax.set(title=title, xlabel="Sample offset within fixed row", ylabel="Amplitude")
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def plot_fixed_boundary_diagnostics(
    internal_offset_scores: np.ndarray,
    fixed_boundary_score: float,
    output: str | Path,
    *,
    title: str = "Fixed-boundary sharpness diagnostic",
) -> None:
    scores = np.asarray(internal_offset_scores, dtype=np.float64).reshape(-1)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(scores, bins=80, color="#74a9cf", edgecolor="white", alpha=0.85)
    ax.axvline(fixed_boundary_score, color="#d7301f", linewidth=1.5, label=f"fixed boundary mean={fixed_boundary_score:.4g}")
    ax.set(title=title, xlabel="Mean abs first difference at an offset", ylabel="Offset count")
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def plot_boundary_distance_histogram(
    distances: np.ndarray,
    output: str | Path,
    *,
    title: str = "Fixed vs sliding boundary nearest-distance",
) -> None:
    values = np.asarray(distances, dtype=np.float64).reshape(-1)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(values, bins=80, color="#41ab5d", edgecolor="white")
    ax.set(title=title, xlabel="Nearest sliding-boundary distance (samples)", ylabel="Fixed boundary count")
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def plot_cluster_median_waveforms(
    segments: np.ndarray,
    labels: np.ndarray,
    output: str | Path,
    *,
    title: str = "Cluster median waveforms",
) -> None:
    rows = np.asarray(segments, dtype=np.float64)
    labels = np.asarray(labels).reshape(-1)
    fig, ax = plt.subplots(figsize=(10, 5))
    for label in np.unique(labels):
        median = np.median(rows[labels == label], axis=0)
        ax.plot(median, linewidth=1.2, label=f"cluster {int(label)} median")
    ax.set(title=title, xlabel="Sample offset within segment", ylabel="Amplitude")
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def plot_peak_overlay(
    trace: np.ndarray,
    smooth: np.ndarray,
    peaks: np.ndarray,
    output: str | Path,
    *,
    title: str,
    max_points: int = 120_000,
) -> None:
    step = max(1, trace.size // max_points)
    x = np.arange(0, trace.size, step)
    peak_values = smooth[np.asarray(peaks, dtype=np.int64)] if len(peaks) else np.asarray([])
    fig, ax = plt.subplots(figsize=(14, 4))
    ax.plot(x, trace[::step], linewidth=0.4, alpha=0.4, label="trace")
    ax.plot(x, smooth[::step], linewidth=0.7, label="smoothed/peak signal")
    if len(peaks):
        ax.scatter(peaks, peak_values, s=5, color="#c0392b", label="selected rough peaks")
    ax.set(title=title, xlabel="Sample index", ylabel="Amplitude / score")
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(output, dpi=170)
    plt.close(fig)


def plot_fine_boundary_window(
    trace: np.ndarray,
    positions: np.ndarray,
    gradients: np.ndarray,
    *,
    peak: int,
    alpha: int,
    beta: int,
    boundary: int,
    output: str | Path,
) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    lo = int(positions[0])
    hi = int(positions[-1])
    x = np.arange(lo, hi + 1)
    axes[0].plot(x, trace[lo : hi + 1], linewidth=0.8)
    for value, label, color in [
        (peak, "rough peak", "#777777"),
        (alpha, "alpha", "#2c7fb8"),
        (beta, "beta", "#f03b20"),
        (boundary, "midpoint", "#31a354"),
    ]:
        axes[0].axvline(value, color=color, linewidth=1.0, label=label)
    axes[0].set(ylabel="Amplitude", title=f"Fine segmentation window around rough peak {peak}")
    axes[0].legend(loc="best")
    axes[1].plot(positions, gradients, linewidth=0.8, color="#54278f")
    axes[1].axvline(alpha, color="#2c7fb8", linewidth=1.0)
    axes[1].axvline(beta, color="#f03b20", linewidth=1.0)
    axes[1].axvline(boundary, color="#31a354", linewidth=1.0)
    axes[1].set(xlabel="Sample index", ylabel="Right-left mean gradient")
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)
