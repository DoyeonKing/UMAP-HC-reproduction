from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import h5py
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_H5 = PROJECT_ROOT.parent / "02_北邮网安-孙绍飞" / "SPA-GPT-reproduction" / "data" / "3-FPGA_noDelay_RSA.h5"
DEFAULT_OUT = PROJECT_ROOT / "results" / "key_recovery_extension" / "rsa_metadata_audit.json"


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def to_int(values: np.ndarray, order: str) -> int:
    return int.from_bytes(bytes(int(v) & 255 for v in np.asarray(values).reshape(-1)), order)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--h5-path", default=str(DEFAULT_H5))
    parser.add_argument("--output", default=str(DEFAULT_OUT))
    args = parser.parse_args()
    h5_path = Path(args.h5_path)
    fields: dict[str, Any] = {}
    metadata_names = ["N", "E", "D", "ciphertext", "plaintext", "message", "output"]
    with h5py.File(h5_path, "r") as handle:
        for name in metadata_names:
            path = f"/metadata/{name}"
            if path in handle:
                ds = handle[path]
                arr = np.asarray(ds[...])
                fields[name] = {
                    "available": True,
                    "shape": list(ds.shape),
                    "dtype": str(ds.dtype),
                    "min": None if arr.dtype.kind in "OSU" and arr.dtype.kind == "O" else int(arr.min()) if arr.size else None,
                    "max": None if arr.dtype.kind == "O" else int(arr.max()) if arr.size else None,
                    "bit_lengths": {},
                }
            else:
                fields[name] = {"available": False}
        values = {name: np.asarray(handle[f"/metadata/{name}"][...]) for name in ["N", "D", "ciphertext"] if f"/metadata/{name}" in handle}
        e_value = int(np.asarray(handle["/metadata/E"][...]).reshape(())) if "/metadata/E" in handle else None
    interpretations = []
    valid = False
    if {"N", "D", "ciphertext"} <= set(values) and e_value is not None:
        for order in ["big", "little"]:
            n = to_int(values["N"], order)
            d = to_int(values["D"], order)
            c = to_int(values["ciphertext"], order)
            ok = bool(n > 1 and c < n and pow(pow(c, d, n), e_value, n) == c)
            valid = valid or ok
            interpretations.append(
                {
                    "byte_order": order,
                    "N_bit_length": n.bit_length(),
                    "D_bit_length": d.bit_length(),
                    "ciphertext_bit_length": c.bit_length(),
                    "ciphertext_less_than_N": c < n,
                    "reference_D_public_formula_valid": ok,
                }
            )
    out = {
        "stage": "rsa_metadata_audit",
        "created_at_utc": now(),
        "h5_path": str(h5_path),
        "fields": fields,
        "interpretations_tested": interpretations,
        "public_verification_available": bool(valid),
        "note": "If false, candidates cannot be filtered by public fields; this does not prove candidates are wrong.",
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(out, indent=2, ensure_ascii=False, sort_keys=True), encoding="utf-8")
    print(json.dumps(out, indent=2, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
