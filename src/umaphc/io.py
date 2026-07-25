from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import h5py
import numpy as np


def sha256_file(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_trace(h5_path: str | Path, dataset: str) -> np.ndarray:
    """Read one trace without touching any private-key dataset."""
    with h5py.File(Path(h5_path), "r") as handle:
        if dataset not in handle:
            raise KeyError(f"Missing trace dataset: {dataset}")
        trace = np.asarray(handle[dataset][...], dtype=np.float64).reshape(-1)
    if trace.size == 0 or not np.isfinite(trace).all():
        raise ValueError("Trace must be non-empty and finite")
    return trace


def inspect_h5(h5_path: str | Path, include_values: bool = True) -> dict[str, Any]:
    path = Path(h5_path).resolve()
    result: dict[str, Any] = {
        "path": str(path),
        "size_bytes": path.stat().st_size,
        "sha256": sha256_file(path),
        "file_attrs": {},
        "objects": [],
    }
    with h5py.File(path, "r") as handle:
        result["file_attrs"] = {str(k): repr(v) for k, v in handle.attrs.items()}

        def visitor(name: str, obj: h5py.Group | h5py.Dataset) -> None:
            item: dict[str, Any] = {
                "path": "/" + name,
                "kind": "group" if isinstance(obj, h5py.Group) else "dataset",
                "attrs": {str(k): repr(v) for k, v in obj.attrs.items()},
            }
            if isinstance(obj, h5py.Dataset):
                item.update(shape=list(obj.shape), dtype=str(obj.dtype), size=int(obj.size))
                if include_values and obj.size and np.issubdtype(obj.dtype, np.number):
                    values = np.asarray(obj[...])
                    item.update(
                        min=float(np.nanmin(values)),
                        max=float(np.nanmax(values)),
                        mean=float(np.nanmean(values)),
                        std=float(np.nanstd(values)),
                        nan_count=int(np.isnan(values).sum()) if np.issubdtype(values.dtype, np.inexact) else 0,
                        inf_count=int(np.isinf(values).sum()) if np.issubdtype(values.dtype, np.inexact) else 0,
                    )
            result["objects"].append(item)

        handle.visititems(visitor)
    return result


def load_private_key_for_evaluation(h5_path: str | Path, dataset: str, *, allow: bool = False) -> np.ndarray:
    """Deliberately gated label access; core experiment code never calls this."""
    if not allow:
        raise PermissionError("Private-key access is allowed only in the explicit evaluation stage")
    with h5py.File(Path(h5_path), "r") as handle:
        key = np.asarray(handle[dataset][...], dtype=np.uint8).reshape(-1)
    return key

