from __future__ import annotations

import argparse
import csv
import hashlib
from pathlib import Path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Verify prepared SeRMS train/validation/test split files against the published SHA-256 manifest."
    )
    parser.add_argument("--data-root", default="data/new_datasets")
    parser.add_argument("--manifest", default="audit/dataset_split_manifest.csv")
    args = parser.parse_args()

    data_root = Path(args.data_root)
    manifest_path = Path(args.manifest)
    if not manifest_path.exists():
        raise FileNotFoundError(manifest_path)

    dataset_tokens = {
        "GOW": "www_GOW",
        "WEE": "www_WEE",
        "BKC": "www_BKC",
        "TKY": "www_TKY",
    }

    failures = []
    checked = 0
    with manifest_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    for row in rows:
        dataset = row["dataset"]
        token = dataset_tokens[dataset]
        for split, hash_field in (
            ("train", "train_sha256"),
            ("val", "val_sha256"),
            ("test", "test_sha256"),
            ("category", "category_sha256"),
        ):
            matches = sorted(data_root.glob(f"{split}_{token}_*.npz"))
            if len(matches) != 1:
                failures.append(
                    f"{dataset} {split}: expected exactly one {split}_{token}_*.npz, found {len(matches)}"
                )
                continue
            path = matches[0]
            observed = sha256_file(path)
            expected = row[hash_field].strip().lower()
            checked += 1
            status = "OK" if observed == expected else "MISMATCH"
            print(f"{dataset:3s} {split:5s} {status}  {path}")
            if observed != expected:
                failures.append(
                    f"{dataset} {split}: {observed} != expected {expected}"
                )

    if failures:
        print("\nVerification failed:")
        for failure in failures:
            print(f"- {failure}")
        raise SystemExit(1)

    print(f"\nVerified {checked} split files against {manifest_path}.")


if __name__ == "__main__":
    main()
