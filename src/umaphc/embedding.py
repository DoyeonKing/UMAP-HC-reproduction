from __future__ import annotations

import numpy as np
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE


def embed_segments(matrix: np.ndarray, config: dict, *, seed: int) -> tuple[np.ndarray, dict]:
    method = config["method"]
    n_components = int(config.get("n_components", 2))
    if method == "none":
        return np.asarray(matrix, dtype=np.float64), {"method": "none"}
    if method == "pca":
        model = PCA(n_components=n_components, random_state=seed)
        output = model.fit_transform(matrix)
        return output, {"method": "pca", "explained_variance_ratio": model.explained_variance_ratio_.tolist()}
    if method == "tsne":
        model = TSNE(
            n_components=n_components,
            metric=config.get("metric", "euclidean"),
            random_state=seed,
            init="pca",
            learning_rate="auto",
        )
        return model.fit_transform(matrix), {"method": "tsne"}
    if method == "umap":
        from umap import UMAP

        model = UMAP(
            n_neighbors=int(config["n_neighbors"]),
            n_components=n_components,
            metric=config.get("metric", "euclidean"),
            init=config.get("init", "spectral"),
            random_state=seed,
            n_epochs=config.get("epochs"),
            n_jobs=1,
        )
        return model.fit_transform(matrix), {
            "method": "umap",
            "n_neighbors": int(config["n_neighbors"]),
            "n_components": n_components,
            "metric": config.get("metric", "euclidean"),
            "init": config.get("init", "spectral"),
            "random_state": seed,
            "random_state_note": "reproducibility stability setting; not a paper-reported parameter",
            "library_defaults": "UMAP parameters not explicitly listed here use umap-learn defaults",
        }
    raise ValueError(f"Unknown embedding method: {method}")
