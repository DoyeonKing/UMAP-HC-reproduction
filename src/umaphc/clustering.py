from __future__ import annotations

import numpy as np
from scipy.cluster.hierarchy import linkage as scipy_linkage
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import pairwise_distances


def _pam_kmedoids(data: np.ndarray, n_clusters: int, seed: int, max_iter: int = 100) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    distances = pairwise_distances(data, metric="euclidean")
    medoids = np.sort(rng.choice(data.shape[0], size=n_clusters, replace=False))
    labels = np.argmin(distances[:, medoids], axis=1)
    for _ in range(max_iter):
        updated = medoids.copy()
        for cluster in range(n_clusters):
            members = np.flatnonzero(labels == cluster)
            if members.size:
                costs = distances[np.ix_(members, members)].sum(axis=1)
                updated[cluster] = members[int(np.argmin(costs))]
        updated = np.sort(updated)
        new_labels = np.argmin(distances[:, updated], axis=1)
        if np.array_equal(updated, medoids) and np.array_equal(new_labels, labels):
            break
        medoids, labels = updated, new_labels
    return labels.astype(np.int64), medoids


def cluster_embedding(data: np.ndarray, config: dict, *, seed: int) -> tuple[np.ndarray, dict, np.ndarray | None]:
    method = config["method"]
    n_clusters = int(config.get("n_clusters", 2))
    if method == "hierarchical":
        linkage_method = config.get("linkage", "average")
        metric = config.get("metric", "euclidean")
        model = AgglomerativeClustering(n_clusters=n_clusters, linkage=linkage_method, metric=metric)
        labels = model.fit_predict(data)
        tree = scipy_linkage(data, method=linkage_method, metric=metric)
        return labels, {"method": method, "linkage": linkage_method, "metric": metric, "n_clusters": n_clusters}, tree
    if method == "kmeans":
        model = KMeans(n_clusters=n_clusters, random_state=seed, n_init=20)
        return model.fit_predict(data), {"method": method, "inertia": float(model.inertia_)}, None
    if method == "kmedoids":
        labels, medoids = _pam_kmedoids(data, n_clusters, seed)
        return labels, {"method": method, "medoids": medoids.tolist()}, None
    raise ValueError(f"Unknown clustering method: {method}")


def minority_operation_mapping(cluster_labels: np.ndarray) -> np.ndarray:
    """Paper III-C: fewer samples -> multiply/add; more -> square/doubling."""
    values, counts = np.unique(cluster_labels, return_counts=True)
    if values.size != 2 or counts[0] == counts[1]:
        raise ValueError("Frequency mapping requires two clusters with unequal sizes")
    multiply_cluster = values[int(np.argmin(counts))]
    return (cluster_labels == multiply_cluster).astype(np.int8)
