"""Reproducible strict LSTM/DeepMove runner for the SeRMS benchmark.

Training loads train/validation only. Checkpoint selection uses exact
full-candidate validation MRR. Held-out test evaluation is intentionally kept
separate. The same prefix-invariance gate is executed before training.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from SeRMS_fixed import train_causal_core as core
from model.LSTM import LSTM
from model.DeepMove import DeepMove

PROTOCOL = "strict_causal_exact_fullrank_baseline_release_v1"
MODELS = {"LSTM": LSTM, "DeepMove": DeepMove}


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def write_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True), encoding="utf-8")


class Wrapper(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
        self.loc_size = int(model.loc_size)

    def forward(self, batch, mode="train"):
        logits = self.model(batch)
        out = {"logits": logits}
        if mode == "train":
            out["loss"] = F.cross_entropy(logits, batch.Y_location.long())
        return out


def build_model(name, loc_size, user_size):
    model = MODELS[name](loc_size, 48, user_size)
    # Catalog id 0 is a real POI in these released preprocessing files.
    # Sequence padding is excluded by X_lengths/packing, so id 0 must remain trainable.
    for module in model.modules():
        if isinstance(module, nn.Embedding) and module.padding_idx == 0:
            module.padding_idx = None
            with torch.no_grad():
                nn.init.normal_(module.weight[0])
    return Wrapper(model)


def one_row(batch, row, loc, tim, length, target_length):
    x = SimpleNamespace()
    x.X_all_loc = loc
    x.X_all_tim = tim
    x.X_users = batch.X_users[row:row + 1].clone()
    x.X_lengths = [int(length)]
    x.target_lengths = [int(target_length)]
    x.Y_location = batch.Y_location[:target_length].clone()
    return x


def causal_gate(model, loader, mutation_tol=1e-6, shape_tol=1e-4):
    selected = None
    for batch in loader:
        offset = 0
        for row, target_length in enumerate(batch.target_lengths):
            target_length = int(target_length)
            if target_length > 1:
                selected = batch, row, target_length, offset
                break
            offset += target_length
        if selected is not None:
            break
    if selected is None:
        raise RuntimeError("No multi-target sample for causal audit")

    batch, row, target_length, label_offset = selected
    length = int(batch.X_lengths[row])
    cut = length - target_length
    loc = batch.X_all_loc[row:row + 1, :length].clone()
    tim = batch.X_all_tim[row:row + 1, :length].clone()

    full = one_row(batch, row, loc, tim, length, target_length)
    full.Y_location = batch.Y_location[label_offset:label_offset + target_length].clone()

    mut_loc = loc.clone(); mut_tim = tim.clone()
    mut_loc[:, cut + 1:] = (mut_loc[:, cut + 1:] + 1) % model.loc_size
    mut_tim[:, cut + 1:] = (mut_tim[:, cut + 1:] + 17) % 48
    mutated = one_row(batch, row, mut_loc, mut_tim, length, target_length)
    mutated.Y_location = full.Y_location

    truncated = one_row(batch, row, loc[:, :cut + 1], tim[:, :cut + 1], cut + 1, 1)
    truncated.Y_location = full.Y_location[:1]

    # Natural padding test: the first row keeps X_length=cut+1 while tensor width grows.
    pad_loc = torch.cat([loc[:, :cut + 1], torch.full((1, 2), model.loc_size - 1,
                        dtype=torch.long, device=loc.device)], dim=1)
    pad_tim = torch.cat([tim[:, :cut + 1], torch.full((1, 2), 47,
                        dtype=torch.long, device=tim.device)], dim=1)
    padded = SimpleNamespace(
        X_all_loc=torch.cat([pad_loc, pad_loc.clone()], dim=0),
        X_all_tim=torch.cat([pad_tim, pad_tim.clone()], dim=0),
        X_users=batch.X_users[row:row + 1].repeat(2),
        X_lengths=[cut + 1, cut + 3],
        target_lengths=[1, 1],
        Y_location=full.Y_location[:1].repeat(2),
    )

    model.eval()
    with torch.no_grad():
        a = model(full, mode="eval")["logits"][0]
        b = model(mutated, mode="eval")["logits"][0]
        c = model(truncated, mode="eval")["logits"][0]
        d = model(padded, mode="eval")["logits"][0]
    report = {
        "future_mutation_max_abs_diff": float((a-b).abs().max()),
        "full_vs_truncated_max_abs_diff": float((a-c).abs().max()),
        "padding_mutation_max_abs_diff": float((c-d).abs().max()),
        "future_mutation_tolerance": mutation_tol,
        "shape_change_tolerance": shape_tol,
    }
    report["passed"] = (
        report["future_mutation_max_abs_diff"] <= mutation_tol and
        report["full_vs_truncated_max_abs_diff"] <= shape_tol and
        report["padding_mutation_max_abs_diff"] <= shape_tol
    )
    if not report["passed"]:
        raise RuntimeError(f"causal gate failed: {report}")
    return report


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, choices=sorted(MODELS))
    p.add_argument("--dataset", required=True, choices=["www_GOW","www_WEE","www_BKC","www_TKY"])
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--patience", type=int, default=6)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=1e-5)
    p.add_argument("--output_dir", default="repro_runs/strict_baselines")
    args = p.parse_args()

    set_seed(args.seed)
    loader_args = SimpleNamespace(
        dataset=args.dataset, device=args.device, backbone="transformer",
        variant="geo_v4_off_matched", model_path=str(ROOT / "params" / "pythia-70M"),
        category_source="real" if args.dataset != "www_BKC" else "auto",
        category_shuffle_seed=73129, spatial_shuffle_seed=73129,
        pseudo_bins_lat=8, pseudo_bins_lng=8, use_time=True, use_user=True,
        hidden_size=512, user_dim=64, category_dim=64, spatial_dim=64,
        dropout=0.1, batch_size=args.batch_size, seed=args.seed,
    )
    (train_loader, val_loader, _), _, _, meta = core.load_experiment_data(loader_args, include_test=False)
    model = build_model(args.model, meta["loc_size"], meta["user_size"]).to(args.device)
    gate = causal_gate(model, val_loader)

    run_dir = Path(args.output_dir) / args.dataset / args.model / f"seed_{args.seed}"
    manifest = {
        "protocol": PROTOCOL,
        "dataset": args.dataset,
        "model": args.model,
        "seed": args.seed,
        "selection_metric": "exact_full_candidate_mrr",
        "query_counts": meta["query_counts"],
        "test_loaded_during_training": False,
        "causal_gate": gate,
    }
    write_json(run_dir / "run_manifest.json", manifest)

    opt = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=2, min_lr=1e-6)
    best = -math.inf; stale = 0; best_epoch = -1; best_metrics = None; best_state = None
    for epoch in range(args.epochs):
        loss = core.train_one_epoch(model, train_loader, opt)
        metrics, _ = core.evaluate(model, val_loader)
        score = float(metrics["mrr"]); sched.step(score)
        print(json.dumps({"epoch":epoch,"loss":float(loss),"validation":metrics}, sort_keys=True))
        if score > best:
            best = score; stale = 0; best_epoch = epoch; best_metrics = dict(metrics)
            best_state = copy.deepcopy({k:v.detach().cpu() for k,v in model.state_dict().items()})
        else:
            stale += 1
        if stale >= args.patience:
            break

    ckpt = run_dir / "best_model.pt"
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict":best_state,"protocol":PROTOCOL,"dataset":args.dataset,
                "model":args.model,"seed":args.seed,"best_epoch":best_epoch,
                "validation_metrics":best_metrics,"causal_gate":gate}, ckpt)
    complete = {
        "best_epoch": best_epoch,
        "validation_metrics": best_metrics,
        "checkpoint_sha256": hashlib.sha256(ckpt.read_bytes()).hexdigest(),
        "test_loaded_during_training": False,
    }
    write_json(run_dir / "training_complete.json", complete)


if __name__ == "__main__":
    main()
