from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau

from SeRMS_fixed import train_causal_core as core

ROOT = core.ROOT
BASELINE_ROOT = ROOT / "modify1" / "baselines"
sys.path.insert(0, str(BASELINE_ROOT))

MODELS = {
    "LSTM", "DeepMove", "LSTPM", "PLSPL",
    "STAN", "CACSR", "HMTGRN",
}
PROTOCOL = "strict_causal_exact_fullrank_baseline_v2"


class CausalSTAN(nn.Module):
    """Strictly causal adaptation of the repository STAN implementation.

    The repository version applies full-sequence self-attention with only a
    padding mask. Here an upper-triangular hard mask is added, while retaining
    the same embeddings, history attention, and prediction structure.
    """

    def __init__(
        self,
        loc_size,
        tim_size,
        user_size,
        loc_emb=256,
        tim_emb=64,
        uid_emb=64,
        hidden=256,
        dropout=0.3,
        n_heads=4,
    ):
        super().__init__()
        self.loc_size = int(loc_size)
        self.tim_size = int(tim_size)
        self.hidden = int(hidden)
        self.emb_loc = nn.Embedding(loc_size, loc_emb)
        self.emb_tim = nn.Embedding(tim_size, tim_emb)
        self.emb_uid = nn.Embedding(user_size, uid_emb)
        self.input_proj = nn.Linear(loc_emb + tim_emb, hidden)
        self.self_attn = nn.MultiheadAttention(
            hidden, n_heads, dropout=dropout, batch_first=True
        )
        self.norm1 = nn.LayerNorm(hidden)
        self.ffn = nn.Sequential(
            nn.Linear(hidden, hidden * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden * 2, hidden),
        )
        self.norm2 = nn.LayerNorm(hidden)
        self.st_attn_q = nn.Linear(hidden, hidden)
        self.st_attn_k = nn.Linear(hidden, hidden)
        self.st_attn_v = nn.Linear(hidden, hidden)
        self.fc = nn.Linear(hidden + uid_emb, loc_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, batch):
        locs = batch.X_all_loc
        tims = batch.X_all_tim
        users = batch.X_users
        device = locs.device
        lengths_t = torch.as_tensor(batch.X_lengths, dtype=torch.long, device=device)
        cur_lens_t = torch.as_tensor(batch.target_lengths, dtype=torch.long, device=device)
        x = torch.cat(
            [self.emb_loc(locs), self.emb_tim(tims % self.tim_size)], dim=-1
        )
        x = self.dropout(self.input_proj(x))
        width = x.size(1)
        padding_mask = (
            torch.arange(width, device=device).unsqueeze(0)
            >= lengths_t.unsqueeze(1)
        )
        causal_mask = torch.triu(
            torch.ones((width, width), device=device, dtype=torch.bool),
            diagonal=1,
        )
        attended, _ = self.self_attn(
            x,
            x,
            x,
            attn_mask=causal_mask,
            key_padding_mask=padding_mask,
            need_weights=False,
        )
        x = self.norm1(x + attended)
        x = self.norm2(x + self.ffn(x))

        positions = torch.arange(width, device=device).unsqueeze(0)
        history_end = (lengths_t - cur_lens_t).unsqueeze(1)
        history_mask = (
            (positions < history_end)
            & (positions < lengths_t.unsqueeze(1))
        )
        query_mask = (
            (positions >= history_end)
            & (positions < lengths_t.unsqueeze(1))
        )
        query_index = query_mask.nonzero(as_tuple=False)
        batch_index, time_index = query_index[:, 0], query_index[:, 1]
        query = self.st_attn_q(x[batch_index, time_index])
        keys = self.st_attn_k(x[batch_index])
        values = self.st_attn_v(x[batch_index])
        scores = torch.einsum("nh,nlh->nl", query, keys) / math.sqrt(self.hidden)
        valid_history = history_mask[batch_index]
        scores = scores.masked_fill(~valid_history, float("-inf"))
        attention = torch.zeros_like(scores)
        has_history = valid_history.any(dim=1)
        if torch.any(has_history):
            attention[has_history] = F.softmax(scores[has_history], dim=1)
        context = torch.einsum("nl,nlh->nh", attention, values)
        user_embedding = self.emb_uid(users)[batch_index]
        return self.fc(self.dropout(torch.cat([context, user_embedding], dim=1)))


def set_seed(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def build_baseline(name: str, loc_size: int, user_size: int):
    if name == "LSTM":
        from model.LSTM import LSTM
        model = LSTM(loc_size, 48, user_size)
    elif name == "DeepMove":
        from model.DeepMove import DeepMove
        model = DeepMove(loc_size, 48, user_size)
    elif name == "LSTPM":
        from model.LSTPM import LSTPM
        model = LSTPM(loc_size, 48, user_size)
    elif name == "PLSPL":
        from model.PLSPL import PLSPL
        model = PLSPL(loc_size, 48, user_size)
    elif name == "STAN":
        model = CausalSTAN(loc_size, 48, user_size)
    elif name == "CACSR":
        from model.CACSR import CACSR
        model = CACSR(loc_size, 48, user_size)
    elif name == "HMTGRN":
        from model.HMTGRN import HMTGRN
        model = HMTGRN(loc_size, 48, user_size)
    else:
        raise ValueError(name)
    # In this pipeline, location/category ID 0 is a genuine catalog item.
    # Padding is excluded by X_lengths/packing, so freezing row 0 would create
    # an unfair blind spot for the baseline.
    for module in model.modules():
        if isinstance(module, nn.Embedding) and module.padding_idx == 0:
            module.padding_idx = None
            with torch.no_grad():
                nn.init.normal_(module.weight[0])
    return model


class BaselineWrapper(nn.Module):
    def __init__(self, model: nn.Module, model_name: str):
        super().__init__()
        self.model = model
        self.model_name = str(model_name)
        self.loc_size = int(model.loc_size)

    def forward(self, batch, mode="train"):
        auxiliary = None
        if self.model_name == "HMTGRN":
            if mode == "train":
                logits, auxiliary_logits, auxiliary_labels = self.model(
                    batch, return_aux=True
                )
                auxiliary = self.model.aux_loss(
                    auxiliary_logits,
                    auxiliary_labels,
                    self.model.aux_loss_weight,
                )
            else:
                logits = self.model(batch, return_aux=False)
        else:
            logits = self.model(batch)
            if mode == "train" and self.model_name == "CACSR":
                auxiliary = self.model.contrastive_loss
        output = {"logits": logits}
        if mode == "train":
            loss = F.cross_entropy(logits, batch.Y_location.long())
            if auxiliary is not None:
                loss = loss + auxiliary.to(loss.device)
            output["loss"] = loss
        return output


def parameter_hash(model):
    digest = hashlib.sha256()
    count = 0
    for name, parameter in sorted(model.named_parameters()):
        digest.update(name.encode("utf-8"))
        digest.update(parameter.detach().cpu().contiguous().numpy().tobytes())
        count += int(parameter.numel())
    return count, digest.hexdigest()


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def single_row_batch(batch, row: int, locations, times, length: int, target_length: int, geohash=None):
    result = SimpleNamespace()
    result.X_all_loc = locations
    result.X_all_tim = times
    result.X_users = batch.X_users[row:row + 1].clone()
    result.X_lengths = [int(length)]
    result.target_lengths = [int(target_length)]
    result.Y_location = batch.Y_location[:target_length].clone()
    if geohash is not None:
        result.X_all_geohash = geohash
    return result


def assert_logit_prefix_invariance(wrapper, loader, mutation_tolerance=1e-6, shape_tolerance=1e-4):
    selected = None
    for batch in loader:
        offset = 0
        for row, target_length in enumerate(batch.target_lengths):
            target_length = int(target_length)
            if target_length > 1:
                selected = (batch, row, target_length, offset)
                break
            offset += target_length
        if selected is not None:
            break
    if selected is None:
        raise RuntimeError("No multi-target validation sample")
    batch, row, target_length, label_offset = selected
    length = int(batch.X_lengths[row])
    cut = length - target_length
    locations = batch.X_all_loc[row:row + 1, :length].clone()
    times = batch.X_all_tim[row:row + 1, :length].clone()
    geohash = None
    if hasattr(batch, "X_all_geohash") and torch.is_tensor(batch.X_all_geohash):
        geohash = batch.X_all_geohash[row:row + 1, :length].clone()

    full_batch = single_row_batch(batch, row, locations, times, length, target_length, geohash)
    full_batch.Y_location = batch.Y_location[label_offset:label_offset + target_length].clone()

    mutated_locations = locations.clone()
    mutated_times = times.clone()
    mutated_locations[:, cut + 1:] = (mutated_locations[:, cut + 1:] + 1) % wrapper.loc_size
    mutated_times[:, cut + 1:] = (mutated_times[:, cut + 1:] + 17) % 48
    mutated_geohash = geohash.clone() if geohash is not None else None
    if mutated_geohash is not None and cut + 1 < mutated_geohash.size(1):
        mutated_geohash[:, cut + 1:] = (mutated_geohash[:, cut + 1:] + 1) % 36
    mutated_batch = single_row_batch(
        batch, row, mutated_locations, mutated_times, length, target_length, mutated_geohash
    )
    mutated_batch.Y_location = full_batch.Y_location

    truncated_geohash = geohash[:, :cut + 1] if geohash is not None else None
    truncated_batch = single_row_batch(
        batch, row, locations[:, :cut + 1], times[:, :cut + 1], cut + 1, 1, truncated_geohash
    )
    truncated_batch.Y_location = full_batch.Y_location[:1]

    # Natural padding audit: add a second, genuinely longer row so the tested
    # first row is padded by the collated tensor width while retaining its own
    # shorter X_length. Some baseline implementations assume tensor width equals
    # the maximum true length in the batch, as the real collate function does.
    first_locations = torch.cat([
        locations[:, :cut + 1],
        torch.full((1, 2), wrapper.loc_size - 1, device=locations.device, dtype=torch.long),
    ], dim=1)
    second_locations = first_locations.clone()
    first_times = torch.cat([
        times[:, :cut + 1],
        torch.full((1, 2), 47, device=times.device, dtype=torch.long),
    ], dim=1)
    second_times = first_times.clone()
    padded_batch = SimpleNamespace()
    padded_batch.X_all_loc = torch.cat([first_locations, second_locations], dim=0)
    padded_batch.X_all_tim = torch.cat([first_times, second_times], dim=0)
    padded_batch.X_users = batch.X_users[row:row + 1].repeat(2)
    padded_batch.X_lengths = [cut + 1, cut + 3]
    padded_batch.target_lengths = [1, 1]
    padded_batch.Y_location = full_batch.Y_location[:1].repeat(2)
    if geohash is not None:
        pad_shape = list(geohash[:, :cut + 1].shape)
        pad_shape[1] = 2
        first_geohash = torch.cat([
            geohash[:, :cut + 1],
            torch.zeros(pad_shape, device=geohash.device, dtype=geohash.dtype),
        ], dim=1)
        padded_batch.X_all_geohash = torch.cat([first_geohash, first_geohash.clone()], dim=0)

    wrapper.eval()
    with torch.no_grad():
        full = wrapper(full_batch, mode="eval")["logits"][0]
        mutated = wrapper(mutated_batch, mode="eval")["logits"][0]
        truncated = wrapper(truncated_batch, mode="eval")["logits"][0]
        padded = wrapper(padded_batch, mode="eval")["logits"][0]
    future_diff = float((full - mutated).abs().max().item())
    truncated_diff = float((full - truncated).abs().max().item())
    padding_diff = float((truncated - padded).abs().max().item())
    result = {
        "passed": bool(
            future_diff <= mutation_tolerance
            and truncated_diff <= shape_tolerance
            and padding_diff <= shape_tolerance
        ),
        "future_mutation_tolerance": float(mutation_tolerance),
        "shape_change_tolerance": float(shape_tolerance),
        "sequence_length": length,
        "target_length": target_length,
        "tested_absolute_position": cut,
        "future_mutation_max_abs_diff": future_diff,
        "full_vs_truncated_max_abs_diff": truncated_diff,
        "padding_mutation_max_abs_diff": padding_diff,
    }
    if not result["passed"]:
        raise RuntimeError(f"Baseline causal audit failed: {result}")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=sorted(MODELS))
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--device", default="cuda:3")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-5)
    parser.add_argument("--max_train_batches", type=int, default=None)
    parser.add_argument("--max_eval_batches", type=int, default=None)
    parser.add_argument("--audit_only", action="store_true")
    parser.add_argument("--output_dir", default="SeRMS_fixed/causal_runs/strict_baselines_v1")
    args = parser.parse_args()

    set_seed(args.seed)
    loader_args = SimpleNamespace(
        dataset=args.dataset,
        device=args.device,
        backbone="transformer",
        variant="geo_v4_off_matched",
        model_path=str(ROOT / "params" / "pythia-70M"),
        category_source="real" if args.dataset != "www_BKC" else "auto",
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
        batch_size=args.batch_size,
        seed=args.seed,
    )
    loaders, _, _, metadata = core.load_experiment_data(loader_args, include_test=False)
    train_loader, val_loader, _ = loaders
    wrapper = BaselineWrapper(
        build_baseline(args.model, metadata["loc_size"], metadata["user_size"]),
        args.model,
    )
    count, init_hash = parameter_hash(wrapper)
    wrapper = wrapper.to(args.device)
    set_seed(args.seed)
    causal_audit = assert_logit_prefix_invariance(wrapper, val_loader)

    run_dir = Path(args.output_dir) / args.dataset / args.model / f"seed_{args.seed}"
    diagnostic_only = args.audit_only or args.max_train_batches is not None or args.max_eval_batches is not None
    manifest = {
        "protocol": PROTOCOL,
        "dataset": args.dataset,
        "model": args.model,
        "seed": int(args.seed),
        "parameters": int(count),
        "initial_parameter_sha256": init_hash,
        "query_counts": metadata["query_counts"],
        "selection_metric": "exact_full_candidate_mrr",
        "valid_catalog_id_zero_unfrozen": True,
        "implementation_note": (
            "strict causal adaptation with triangular self-attention mask"
            if args.model == "STAN"
            else (
                "adapted hierarchical auxiliary baseline; graph component omitted"
                if args.model == "HMTGRN"
                else "repository adapted implementation"
            )
        ),
        "test_loaded": False,
        "causal_audit": causal_audit,
        "diagnostic_only": diagnostic_only,
        "max_train_batches": args.max_train_batches,
        "max_eval_batches": args.max_eval_batches,
    }
    write_json(run_dir / "run_manifest.json", manifest)
    write_json(run_dir / "causal_invariance.json", causal_audit)
    print(json.dumps({"stage": "audit", **manifest}, sort_keys=True), flush=True)
    if args.audit_only:
        return

    optimizer = AdamW(wrapper.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2, min_lr=1e-6)
    best = -math.inf
    best_epoch = -1
    best_metrics = None
    best_state = None
    stale = 0
    for epoch in range(int(args.epochs)):
        started = time.time()
        loss = core.train_one_epoch(wrapper, train_loader, optimizer, args.max_train_batches)
        metrics, _ = core.evaluate(wrapper, val_loader, args.max_eval_batches)
        score = float(metrics["mrr"])
        scheduler.step(score)
        print(json.dumps({
            "epoch": epoch,
            "loss": float(loss),
            "mrr": score,
            "acc1": float(metrics["acc@1"]),
            "hr20": float(metrics["hr@20"]),
            "seconds": time.time() - started,
        }, sort_keys=True), flush=True)
        if score > best:
            best = score
            best_epoch = epoch
            best_metrics = dict(metrics)
            best_state = copy.deepcopy({name: value.detach().cpu() for name, value in wrapper.state_dict().items()})
            stale = 0
        else:
            stale += 1
        if stale >= int(args.patience):
            break
    if best_state is None:
        raise RuntimeError("No baseline checkpoint selected")
    wrapper.load_state_dict(best_state)
    checkpoint_path = run_dir / "best_model.pt"
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": best_state,
        "protocol": PROTOCOL,
        "dataset": args.dataset,
        "model": args.model,
        "seed": int(args.seed),
        "best_epoch": int(best_epoch),
        "validation_metrics": best_metrics,
        "causal_audit": causal_audit,
    }, checkpoint_path)
    result = {
        "protocol": PROTOCOL,
        "dataset": args.dataset,
        "model": args.model,
        "seed": int(args.seed),
        "best_epoch": int(best_epoch),
        "validation_metrics": best_metrics,
        "checkpoint": checkpoint_path.name,
        "checkpoint_sha256": hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(),
        "checkpoint_bytes": int(checkpoint_path.stat().st_size),
        "test_loaded": False,
        "training_complete": True,
        "diagnostic_only": diagnostic_only,
    }
    write_json(run_dir / "validation_metrics.json", best_metrics)
    write_json(run_dir / "training_complete.json", result)
    print(json.dumps({"stage": "complete", **result}, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
