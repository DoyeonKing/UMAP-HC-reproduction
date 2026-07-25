from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path

import yaml


FIELDS = [
    "experiment_id",
    "role",
    "seed",
    "segmentation",
    "embedding",
    "clustering",
    "linkage",
    "alignment",
    "alignment_target",
    "status",
    "silhouette",
    "davies_bouldin",
    "calinski_harabasz",
    "cluster_sizes",
    "operation_accuracy",
    "nmi",
    "ari",
    "key_bit_accuracy_prefix",
    "operation_grammar_valid",
    "complete_key_exact",
    "output_dir",
]


def _read_run_paths(path: Path) -> list[Path]:
    for encoding in ("utf-8", "utf-8-sig", "gbk", "mbcs"):
        try:
            text = path.read_text(encoding=encoding)
            return [Path(line.strip()) for line in text.splitlines() if line.strip()]
        except UnicodeDecodeError:
            continue
    raise UnicodeDecodeError("unknown", b"", 0, 1, f"Cannot decode {path}")


def summarize(run_log: Path, output_prefix: Path, *, main_count: int = 5) -> dict:
    runs = _read_run_paths(run_log)
    rows = []
    main_rows = []
    for index, run in enumerate(runs):
        summary = json.loads((run / "run_summary.json").read_text(encoding="utf-8"))
        internal = json.loads((run / "metrics_internal.json").read_text(encoding="utf-8"))
        external = json.loads((run / "metrics_external.json").read_text(encoding="utf-8"))
        config = yaml.safe_load((run / "config.yaml").read_text(encoding="utf-8"))
        role = "main_multiseed" if index < main_count else "required_baseline"
        row = {
            "experiment_id": run.name,
            "role": role,
            "seed": summary["seed"],
            "segmentation": config["segmentation"]["method"],
            "embedding": config["embedding"]["method"],
            "clustering": config["clustering"]["method"],
            "linkage": config["clustering"].get("linkage"),
            "alignment": config["segmentation"].get("alignment", {}).get("method"),
            "alignment_target": config["segmentation"].get("alignment", {}).get("target"),
            "status": summary["status"],
            "silhouette": internal.get("silhouette"),
            "davies_bouldin": internal.get("davies_bouldin"),
            "calinski_harabasz": internal.get("calinski_harabasz"),
            "cluster_sizes": json.dumps(internal.get("cluster_sizes"), ensure_ascii=False),
            "operation_accuracy": external.get("operation_accuracy"),
            "nmi": external.get("nmi"),
            "ari": external.get("ari"),
            "key_bit_accuracy_prefix": external.get("key_bit_accuracy_prefix"),
            "operation_grammar_valid": external.get("operation_grammar_valid"),
            "complete_key_exact": external.get("complete_key_exact"),
            "output_dir": str(run),
        }
        rows.append(row)
        if role == "main_multiseed":
            main_rows.append(row)

    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    csv_path = output_prefix.with_suffix(".csv")
    with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    aggregate = {
        "run_log": str(run_log),
        "csv": str(csv_path),
        "main_count": len(main_rows),
        "baseline_count": len(rows) - len(main_rows),
    }
    if main_rows:
        accuracies = [float(row["operation_accuracy"]) for row in main_rows]
        nmis = [float(row["nmi"]) for row in main_rows]
        key_bits = [float(row["key_bit_accuracy_prefix"]) for row in main_rows]
        aggregate.update(
            operation_accuracy_mean=sum(accuracies) / len(accuracies),
            operation_accuracy_std=statistics.pstdev(accuracies),
            operation_accuracy_best=max(accuracies),
            operation_accuracy_worst=min(accuracies),
            nmi_mean=sum(nmis) / len(nmis),
            nmi_std=statistics.pstdev(nmis),
            key_bit_accuracy_mean=sum(key_bits) / len(key_bits),
            key_bit_accuracy_std=statistics.pstdev(key_bits),
        )
    json_path = output_prefix.with_suffix(".json")
    json_path.write_text(json.dumps(aggregate, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")
    return aggregate


def main() -> int:
    parser = argparse.ArgumentParser(description="Summarize UMAP-HC run-all outputs.")
    parser.add_argument("run_log", type=Path)
    parser.add_argument("--output-prefix", type=Path, required=True)
    parser.add_argument("--main-count", type=int, default=5)
    args = parser.parse_args()
    print(json.dumps(summarize(args.run_log, args.output_prefix, main_count=args.main_count), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
