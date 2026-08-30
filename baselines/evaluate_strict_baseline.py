from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

core = None

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))
try:
    from strict_baseline_runtime_v2 import BaselineWrapper, build_baseline
except ImportError:
    from _migration_meta.runtime_tools.strict_baseline_runtime_v2 import BaselineWrapper, build_baseline


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    p = argparse.ArgumentParser(description="Evaluate one frozen strict-baseline checkpoint on held-out test")
    p.add_argument("--run_dir", required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--allow_retest", action="store_true")
    args = p.parse_args()

    global core
    from SeRMS_fixed import train_causal_core as _core
    core = _core

    run_dir = Path(args.run_dir).resolve()
    manifest = read_json(run_dir / "run_manifest.json")
    complete = read_json(run_dir / "training_complete.json")
    out = run_dir / "test_metrics.json"
    if out.exists() and not args.allow_retest:
        raise FileExistsError(f"Refusing to overwrite existing {out}")
    if manifest.get("test_loaded") is not False or complete.get("test_loaded") is not False:
        raise RuntimeError("Training/model-selection receipt must certify test_loaded=false")
    if not complete.get("training_complete"):
        raise RuntimeError("training_complete.json does not certify completed training")

    ckpt_path = run_dir / complete["checkpoint"]
    ckpt_sha = sha256_file(ckpt_path)
    if ckpt_sha != complete.get("checkpoint_sha256"):
        raise RuntimeError("Checkpoint SHA-256 mismatch")

    dataset = manifest["dataset"]
    seed = int(manifest["seed"])
    model_name = manifest["model"]
    loader_args = SimpleNamespace(
        dataset=dataset,
        device=args.device,
        backbone="transformer",
        variant="geo_v4_off_matched",
        model_path=str(ROOT / "params" / "pythia-70M"),
        category_source="real" if dataset != "www_BKC" else "auto",
        category_shuffle_seed=73129,
        spatial_shuffle_seed=73129,
        pseudo_bins_lat=8,
        pseudo_bins_lng=8,
        use_time=True,
        use_user=True,
        hidden_size=512,
        user_dim=64,
        category_dim=64,
        spatial_dim=64,
        dropout=0.1,
        batch_size=32,
        seed=seed,
    )
    loaders, _, _, metadata = core.load_experiment_data(loader_args, include_test=True)
    _, val_loader, test_loader = loaders
    if test_loader is None:
        raise RuntimeError("Held-out test loader was not constructed")

    wrapper = BaselineWrapper(
        build_baseline(model_name, metadata["loc_size"], metadata["user_size"]),
        model_name,
    ).to(args.device)
    state = torch.load(ckpt_path, map_location="cpu")
    wrapper.load_state_dict(state["state_dict"], strict=True)

    audit = core.evaluate(wrapper, val_loader, None)[0]
    sealed_val = complete["validation_metrics"]
    if abs(float(audit["mrr"]) - float(sealed_val["mrr"])) > 1e-10:
        raise RuntimeError(f"Validation replay mismatch: {audit['mrr']} vs {sealed_val['mrr']}")

    test_metrics, _ = core.evaluate(wrapper, test_loader, None)
    receipt = {
        "protocol": manifest["protocol"],
        "dataset": dataset,
        "model": model_name,
        "seed": seed,
        "checkpoint_sha256": ckpt_sha,
        "validation_replay_mrr": float(audit["mrr"]),
        "validation_sealed_mrr": float(sealed_val["mrr"]),
        "validation_replay_abs_diff": abs(float(audit["mrr"]) - float(sealed_val["mrr"])),
        "test_file_sha256": metadata["data_sha256"]["test"],
        "test_metrics": test_metrics,
        "test_evaluation_only": True,
    }
    core.write_json(out, receipt)
    print(json.dumps(receipt, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
