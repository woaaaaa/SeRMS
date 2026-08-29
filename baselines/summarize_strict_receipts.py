from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path

DATASET_ORDER = ["www_GOW", "www_WEE", "www_BKC", "www_TKY"]
MODEL_ORDER = ["LSTM", "DeepMove"]


def read_receipts(root: Path):
    rows = []
    for path in sorted(root.glob("www_*/**/seed_*/test_metrics.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        metrics = payload["test_metrics"]
        rows.append({
            "dataset": payload["dataset"],
            "model": payload["model"],
            "seed": int(payload["seed"]),
            "mrr": float(metrics["mrr"]),
            "mrr@20": float(metrics["mrr@20"]),
            "num_queries": int(metrics["num_queries"]),
            "validation_replay_abs_diff": float(payload["validation_replay_abs_diff"]),
            "checkpoint_sha256": payload["checkpoint_sha256"],
            "test_file_sha256": payload["test_file_sha256"],
            "receipt": str(path),
        })
    return rows


def aggregate(rows):
    result = []
    for model in MODEL_ORDER:
        for dataset in DATASET_ORDER:
            group = [r for r in rows if r["model"] == model and r["dataset"] == dataset]
            if not group:
                continue
            vals = [r["mrr"] for r in group]
            result.append({
                "model": model,
                "dataset": dataset,
                "n_seeds": len(group),
                "seeds": ",".join(str(r["seed"]) for r in group),
                "exact_mrr_mean": sum(vals) / len(vals),
                "exact_mrr_sample_std": statistics.stdev(vals) if len(vals) > 1 else 0.0,
                "max_validation_replay_abs_diff": max(r["validation_replay_abs_diff"] for r in group),
            })
    return result


def write_csv(path: Path, rows):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser(description="Regenerate strict baseline summary directly from held-out receipts")
    p.add_argument("--root", required=True)
    p.add_argument("--per_seed_csv")
    p.add_argument("--summary_csv")
    args = p.parse_args()

    rows = read_receipts(Path(args.root))
    summary = aggregate(rows)
    if args.per_seed_csv:
        write_csv(Path(args.per_seed_csv), rows)
    if args.summary_csv:
        write_csv(Path(args.summary_csv), summary)

    for row in summary:
        print(
            f'{row["model"]:8s} {row["dataset"]:7s} '
            f'n={row["n_seeds"]} exact_MRR={row["exact_mrr_mean"]:.6f} '
            f'+/- {row["exact_mrr_sample_std"]:.6f} '
            f'max_val_replay_diff={row["max_validation_replay_abs_diff"]:.3e}'
        )


if __name__ == "__main__":
    main()
