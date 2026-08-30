"""Self-contained runner for the task-aligned adapted baseline family.

The implementations used by this runner are vendored under
``baselines/adapted_bundle/model``. Training follows the common batched
trajectory interface and selects checkpoints by validation Accuracy@20. Final
test evaluation adds complete-catalog Accuracy@K and exact MRR directly from
candidate logits.
"""
from __future__ import annotations

import argparse
import configparser
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from SeRMS_fixed.preprocess import load_data as preprocess

MODELS = (
    "PLSPL", "STAN", "SimCSE", "VaSCL", "ReMVC", "SML", "NSTPP", "DSTPP",
    "HMTGRN", "LightMove", "CACSR",
)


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


def load_config(path: Path) -> dict:
    parser = configparser.ConfigParser()
    parser.read(path)
    result = {}
    for section in parser.sections():
        for key, value in parser.items(section):
            try:
                result[key] = int(value)
            except ValueError:
                try:
                    result[key] = float(value)
                except ValueError:
                    result[key] = value
    return result


def build_model(name: str, cfg: dict):
    module = __import__(f"baselines.adapted_bundle.model.{name}", fromlist=[name])
    cls = getattr(module, name)
    return cls(cfg["loc_size"], 48, cfg["user_size"])


def load_loaders(config: dict, data_root: Path):
    dataset = config["dataset_name"]
    stem = (
        f"{dataset}_{config.get('max_his_period_days', 120)}H"
        f"{config.get('max_merge_seconds_limit', 10800)}M"
        f"{config.get('max_delta_mins', 1440)}d"
        f"{config.get('min_session_mins', 1440)}s"
        f"{config.get('least_disuser_count', 10)}P"
        f"{config.get('least_checkins_count', 10)}U"
    )
    data_root_text = str(data_root.resolve()) + os.sep
    train, val, test, *_ = preprocess.load_dataset_for_MobilityLLM(
        stem, save_split=True, data_root=data_root_text, device=config["device"]
    )
    batch_size = int(config["batch_size"])
    collate = preprocess.collate_session_based
    train_loader = DataLoader(
        train, batch_size=batch_size, shuffle=True, collate_fn=collate, drop_last=True
    )
    val_loader = DataLoader(
        val, batch_size=batch_size, shuffle=False, collate_fn=collate, drop_last=False
    )
    test_loader = DataLoader(
        test, batch_size=batch_size, shuffle=False, collate_fn=collate, drop_last=False
    )
    config["loc_size"] = train.venue_cnt
    config["user_size"] = train.user_cnt
    return train_loader, val_loader, test_loader, config


def train_epoch(model, loader, optimizer):
    model.train()
    total = 0.0
    batches = 0
    model_name = type(model).__name__
    for batch in loader:
        aux = torch.tensor(0.0, device=batch.Y_location.device)
        if model_name == "HMTGRN":
            logits, aux_logits, aux_labels = model(batch, return_aux=True)
            aux = type(model).aux_loss(aux_logits, aux_labels, model.aux_loss_weight)
        elif model_name in ("CACSR", "SimCSE", "VaSCL", "ReMVC", "SML", "NSTPP", "DSTPP"):
            logits = model(batch)
            aux = model.contrastive_loss
        else:
            logits = model(batch)
        loss = F.cross_entropy(logits, batch.Y_location) + aux
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        total += float(loss.item())
        batches += 1
    return total / max(batches, 1)


@torch.no_grad()
def evaluate_selection(model, loader):
    model.eval()
    predictions = []
    labels = []
    model_name = type(model).__name__
    for batch in loader:
        logits = model(batch, return_aux=False) if model_name == "HMTGRN" else model(batch)
        _, top = torch.topk(logits, k=20, dim=-1)
        predictions.append(top.cpu())
        labels.append(batch.Y_location.cpu())
    predictions = torch.cat(predictions, 0)
    labels = torch.cat(labels, 0)
    matches = predictions.eq(labels.unsqueeze(1))
    hit = matches.to(torch.float64).cumsum(dim=1).clamp(max=1).mean(dim=0)
    any_match = matches.any(dim=1)
    positions = matches.to(torch.int64).argmax(dim=1) + 1
    reciprocal = torch.where(
        any_match, positions.to(torch.float64).reciprocal(), torch.zeros_like(positions, dtype=torch.float64)
    )
    return {
        "acc@1": float(hit[0].item()),
        "acc@5": float(hit[4].item()),
        "acc@20": float(hit[19].item()),
        "mrr@20": float(reciprocal.mean().item()),
    }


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
    parser.add_argument("--model", required=True, choices=MODELS)
    parser.add_argument("--dataset", required=True, choices=["www_TKY", "www_GOW", "www_WEE", "www_BKC"])
    parser.add_argument("--seed", required=True, type=int, choices=[42, 2024, 31415])
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--data-root", default=str(REPO_ROOT / "data"))
    parser.add_argument("--output-root", required=True)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    config_map = {
        "www_TKY": REPO_ROOT / "config" / "MobilityLLM_tky_POI.conf",
        "www_GOW": REPO_ROOT / "config" / "MobilityLLM_gow_POI.conf",
        "www_WEE": REPO_ROOT / "config" / "MobilityLLM_wee_POI.conf",
        "www_BKC": REPO_ROOT / "config" / "MobilityLLM_bkc_POI.conf",
    }
    config = load_config(config_map[args.dataset])
    config.update({"dataset_name": args.dataset, "device": args.device, "batch_size": args.batch_size})
    train_loader, val_loader, test_loader, config = load_loaders(config, Path(args.data_root))
    model = build_model(args.model, config).to(args.device)
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    scheduler = ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=5, min_lr=1e-6)

    model_source = REPO_ROOT / "baselines" / "adapted_bundle" / "model" / f"{args.model}.py"
    run_dir = Path(args.output_root) / args.model / args.dataset / f"seed_{args.seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "protocol": "adapted_common_interface_exact_fullcatalog_mrr_v2",
        "model": args.model,
        "dataset": args.dataset,
        "seed": args.seed,
        "classification": "A_task_or_scoring_interface_adaptation",
        "runner_sha256": sha256_file(Path(__file__).resolve()),
        "model_source_sha256": sha256_file(model_source),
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
        train_loss = train_epoch(model, train_loader, optimizer)
        validation = evaluate_selection(model, val_loader)
        scheduler.step(validation["acc@20"])
        row = {
            "epoch": epoch,
            "train_loss": float(train_loss),
            "seconds": time.time() - start,
            **validation,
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
