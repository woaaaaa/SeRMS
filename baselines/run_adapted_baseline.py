"""Common-interface runner for task-aligned adapted baseline implementations.

The runner preserves each supplied implementation's training path and checkpoint
selection metric while adding complete-catalog Accuracy@K and exact MRR at final
test time. The adapted implementation bundle is supplied with
``--implementation-root`` and must expose ``train_baseline.py`` with the
``load_config``, ``load_data``, ``_build_model``, ``train_epoch`` and
``evaluate`` interfaces used below.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


@torch.no_grad()
def evaluate_selection(implementation, model, loader):
    return implementation.evaluate(model, loader)


@torch.no_grad()
def evaluate_full_catalog(model, loader):
    model.eval()
    n = 0
    hit1 = hit5 = hit20 = 0
    rr = rr20 = 0.0
    tie_queries = 0
    model_name = type(model).__name__
    for batch in loader:
        logits = model(batch, return_aux=False) if model_name == "HMTGRN" else model(batch)
        labels = batch.Y_location
        target = logits.gather(1, labels.unsqueeze(1))
        ranks = 1 + logits.gt(target).sum(dim=1)
        ties = logits.eq(target).sum(dim=1)
        tie_queries += int((ties > 1).sum().item())
        reciprocal = ranks.to(torch.float64).reciprocal()
        batch_size = int(labels.numel())
        n += batch_size
        hit1 += int((ranks <= 1).sum().item())
        hit5 += int((ranks <= 5).sum().item())
        hit20 += int((ranks <= 20).sum().item())
        rr += float(reciprocal.sum().item())
        rr20 += float(torch.where(ranks <= 20, reciprocal, torch.zeros_like(reciprocal)).sum().item())
    if n == 0:
        raise RuntimeError("empty test set")
    return {
        "acc@1": hit1 / n,
        "acc@5": hit5 / n,
        "acc@20": hit20 / n,
        "mrr": rr / n,
        "mrr@20": rr20 / n,
        "num_queries": n,
        "tie_queries": tie_queries,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--implementation-root", required=True)
    parser.add_argument("--model", required=True, choices=[
        "PLSPL", "STAN", "SimCSE", "VaSCL", "ReMVC", "SML", "NSTPP", "DSTPP",
        "HMTGRN", "LightMove", "CACSR",
    ])
    parser.add_argument("--dataset", required=True, choices=["www_TKY", "www_GOW", "www_WEE", "www_BKC"])
    parser.add_argument("--seed", required=True, type=int, choices=[42, 2024, 31415])
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--output-root", required=True)
    args = parser.parse_args()

    implementation_root = Path(args.implementation_root).resolve()
    source = implementation_root / "train_baseline.py"
    if not source.exists():
        raise FileNotFoundError(f"Expected adapted implementation entry point: {source}")
    sys.path.insert(0, str(implementation_root))
    os.chdir(implementation_root)
    import train_baseline as implementation

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    config_map = {
        "www_TKY": "config/MobilityLLM_tky_POI.conf",
        "www_GOW": "config/MobilityLLM_gow_POI.conf",
        "www_WEE": "config/MobilityLLM_wee_POI.conf",
        "www_BKC": "config/MobilityLLM_bkc_POI.conf",
    }
    config = implementation.load_config(config_map[args.dataset])
    config.update({"dataset_name": args.dataset, "device": args.device, "batch_size": args.batch_size})
    train_loader, val_loader, test_loader, config = implementation.load_data(config)
    model = implementation._build_model(args.model, config).to(args.device)
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    scheduler = ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=5, min_lr=1e-6)

    run_dir = Path(args.output_root) / args.model / args.dataset / f"seed_{args.seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "protocol": "adapted_common_interface_exact_fullcatalog_mrr_v1",
        "model": args.model,
        "dataset": args.dataset,
        "seed": args.seed,
        "classification": "A_task_or_scoring_interface_adaptation",
        "implementation_entry": source.name,
        "implementation_entry_sha256": sha256_file(source),
        "selection_metric": "validation_acc_at_20",
        "final_evaluator": "complete-catalog Accuracy@K and exact MRR",
        "optimizer": {
            "name": "AdamW", "lr": args.lr, "weight_decay": 1e-5,
            "batch_size": args.batch_size, "epochs": args.epochs, "patience": args.patience,
        },
        "started_unix": time.time(),
    }
    write_json(run_dir / "run_manifest.json", manifest)

    best_acc20 = 0.0
    best_state = None
    best_epoch = -1
    bad_epochs = 0
    history = []
    for epoch in range(args.epochs):
        start = time.time()
        train_loss = implementation.train_epoch(model, train_loader, optimizer)
        validation = evaluate_selection(implementation, model, val_loader)
        scheduler.step(validation["acc@20"])
        row = {
            "epoch": epoch,
            "train_loss": float(train_loss),
            "seconds": time.time() - start,
            **{key: float(value) for key, value in validation.items()},
            "lr": float(optimizer.param_groups[0]["lr"]),
        }
        history.append(row)
        write_json(run_dir / "training_history.json", history)
        print(json.dumps(row, sort_keys=True), flush=True)
        if validation["acc@20"] > best_acc20:
            best_acc20 = float(validation["acc@20"])
            best_epoch = epoch
            bad_epochs = 0
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            torch.save({
                "model": args.model,
                "dataset": args.dataset,
                "seed": args.seed,
                "epoch": epoch,
                "state_dict": best_state,
                "validation_metrics": validation,
            }, run_dir / "best_model.pt")
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                break

    if best_state is None:
        raise RuntimeError("no best checkpoint selected")
    model.load_state_dict(best_state)
    checkpoint_hash = sha256_file(run_dir / "best_model.pt")
    write_json(run_dir / "training_complete.json", {
        "training_complete": True,
        "model": args.model,
        "dataset": args.dataset,
        "seed": args.seed,
        "best_epoch": best_epoch,
        "best_validation_acc_at_20": best_acc20,
        "checkpoint": "best_model.pt",
        "checkpoint_sha256": checkpoint_hash,
    })

    test_metrics = evaluate_full_catalog(model, test_loader)
    receipt = {
        "protocol": manifest["protocol"],
        "model": args.model,
        "dataset": args.dataset,
        "seed": args.seed,
        "checkpoint_sha256": checkpoint_hash,
        "selection_metric": manifest["selection_metric"],
        "test_metrics": test_metrics,
        "test_evaluation_count_for_this_run": 1,
        "exact_mrr_definition": "mean(1 / (1 + count(score_j > score_target))) over all test queries",
        "status": "complete",
        "finished_unix": time.time(),
    }
    write_json(run_dir / "test_metrics.json", receipt)
    print(json.dumps(receipt, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
