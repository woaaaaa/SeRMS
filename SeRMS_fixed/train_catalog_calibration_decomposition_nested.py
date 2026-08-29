"""Nested-dev decomposition of category-semantic and geographic catalog calibration."""
from __future__ import annotations

import argparse
import hashlib
import logging
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from SeRMS_fixed.model.causal_core import CausalNextPOIModel, shuffle_category_lookup
from SeRMS_fixed.model.catalog_calibration_decomposition import CatalogCalibrationDecomposition
from SeRMS_fixed.train_causal_core import (
    assert_prefix_invariance,
    audit_initial_parameters,
    evaluate,
    set_seed,
    setup_logging,
    sha256_file,
    write_json,
)
from SeRMS_fixed.train_support_backoff import load_nested_experiment

PROTOCOL_VERSION = "catalog_calibration_decomposition_nested_v1"
VARIANTS = {
    "M0_geo_anchor": {"active_levels": (), "shuffle_category": False},
    "M1_category_only": {"active_levels": (0,), "shuffle_category": False},
    "M2_geo_only": {"active_levels": (1, 2, 3), "shuffle_category": False},
    "M3_category_geo": {"active_levels": (0, 1, 2, 3), "shuffle_category": False},
    "M4_shuffled_category_only": {"active_levels": (0,), "shuffle_category": True},
}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=["www_TKY", "www_WEE"])
    parser.add_argument("--variant", required=True, choices=sorted(VARIANTS))
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--model_path", default=str(ROOT / "params" / "pythia-70M"))
    parser.add_argument("--hidden_size", type=int, default=512)
    parser.add_argument("--user_dim", type=int, default=64)
    parser.add_argument("--spatial_dim", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--select_fraction", type=float, default=0.20)
    parser.add_argument("--frequency_strata", type=int, default=10)
    parser.add_argument("--spatial_shuffle_seed", type=int, default=73129)
    parser.add_argument("--category_shuffle_seed", type=int, default=98531)
    parser.add_argument("--calibration_scale", type=float, default=0.2)
    parser.add_argument(
        "--output_dir",
        default=str(ROOT / "SeRMS_fixed" / "causal_runs" / PROTOCOL_VERSION),
    )
    parser.add_argument("--audit_only", action="store_true")
    parser.add_argument("--max_train_batches", type=int, default=None)
    parser.add_argument("--max_eval_batches", type=int, default=None)
    return parser.parse_args()


def load_static_categories(stem: str, loc_size: int):
    path = ROOT / "data" / "new_datasets" / f"test_{stem}.npz"
    with np.load(path, allow_pickle=False) as archive:
        raw = np.asarray(archive["feature_category"], dtype=np.int64).reshape(-1)
    if raw.size != int(loc_size):
        raise ValueError("feature_category size mismatch")
    _, dense = np.unique(raw, return_inverse=True)
    dense = dense.astype(np.int64, copy=False)
    counts = np.bincount(dense)
    digest = hashlib.sha256(np.ascontiguousarray(dense, dtype="<i8").tobytes()).hexdigest()
    return torch.as_tensor(dense, dtype=torch.long), {
        "source": "static_catalog_feature_category_only",
        "container": str(path.resolve()),
        "trajectory_fields_read": [],
        "num_categories": int(counts.size),
        "min_category_size": int(counts.min()),
        "max_category_size": int(counts.max()),
        "dense_category_sha256": digest,
    }


def make_base(args, metadata, bundle):
    dummy_category = torch.zeros(metadata["loc_size"], dtype=torch.long)
    return CausalNextPOIModel(
        loc_size=metadata["loc_size"],
        user_size=metadata["user_size"],
        category_lookup=dummy_category,
        num_categories=1,
        backbone="transformer",
        model_path=args.model_path,
        hidden_size=args.hidden_size,
        user_dim=args.user_dim,
        category_dim=1,
        category_fusion="none",
        spatial_lookup=bundle["unshuffled_lookup"],
        spatial_vocab_sizes=tuple(len(vocabulary) for vocabulary in bundle["vocabularies"]),
        spatial_dim=args.spatial_dim,
        spatial_fusion="mean",
        spatial_parameterization="fixed",
        use_time=True,
        use_user=True,
        time_vocab_size=48,
        dropout=args.dropout,
    )


def build_catalog(args, metadata, bundle):
    true_category, category_metadata = load_static_categories(
        metadata["dataset_stem"], metadata["loc_size"]
    )
    effective_category = true_category.clone()
    shuffle_metadata = None
    if VARIANTS[args.variant]["shuffle_category"]:
        effective_category = shuffle_category_lookup(true_category, args.category_shuffle_seed)
        true_counts = torch.bincount(true_category)
        shuffled_counts = torch.bincount(effective_category, minlength=true_counts.numel())
        if not torch.equal(true_counts, shuffled_counts):
            raise RuntimeError("category count preservation failed")
        shuffle_metadata = {
            "seed": int(args.category_shuffle_seed),
            "per_category_catalog_counts_preserved": True,
            "changed_fraction": float((effective_category != true_category).float().mean().item()),
        }
    geo_lookup = torch.as_tensor(bundle["unshuffled_lookup"], dtype=torch.long)
    catalog_lookup = torch.cat([effective_category.unsqueeze(1), geo_lookup], dim=1)
    vocabulary_sizes = [category_metadata["num_categories"]] + [
        len(vocabulary) for vocabulary in bundle["vocabularies"]
    ]
    return catalog_lookup, vocabulary_sizes, category_metadata, shuffle_metadata


def make_model(args, metadata, bundle, catalog_lookup, vocabulary_sizes):
    return CatalogCalibrationDecomposition(
        make_base(args, metadata, bundle),
        catalog_lookup,
        vocabulary_sizes,
        active_levels=VARIANTS[args.variant]["active_levels"],
        calibration_scale=args.calibration_scale,
    )


def anchor_equivalence(model, args, metadata, bundle, loader):
    if args.variant != "M0_geo_anchor":
        return None
    set_seed(args.seed)
    reference = make_base(args, metadata, bundle).to(args.device)
    reference.eval()
    model.eval()
    batch = next(iter(loader))
    with torch.no_grad():
        reference_logits = reference(batch, mode="eval")["logits"]
        model_logits = model(batch, mode="eval")["logits"]
    difference = float((reference_logits - model_logits).abs().max().item())
    result = {"max_abs_logit_diff": difference, "tolerance": 1e-6, "passed": difference <= 1e-6}
    del reference
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if not result["passed"]:
        raise RuntimeError(result)
    return result


def train_epoch(model, loader, optimizer, max_batches):
    model.train()
    loss_total = 0.0
    query_total = 0
    for batch_index, batch in enumerate(loader):
        if max_batches is not None and batch_index >= max_batches:
            break
        optimizer.zero_grad(set_to_none=True)
        outputs = model(batch, mode="train")
        outputs["loss"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        queries = int(batch.Y_location.numel())
        query_total += queries
        loss_total += float(outputs["loss"].item()) * queries
    return loss_total / query_total


def main():
    args = parse_args()
    if args.device not in {"cuda", "cuda:0"}:
        raise ValueError("GPU0 only")
    set_seed(args.seed)
    run_dir = Path(args.output_dir) / args.dataset / f"transformer_{args.variant}" / f"seed_{args.seed}"
    if (run_dir / "training_complete.json").exists():
        raise FileExistsError(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = setup_logging(run_dir)
    logging.info(
        "Protocol=%s dataset=%s variant=%s seed=%d GPU0_ONLY=true",
        PROTOCOL_VERSION,
        args.dataset,
        args.variant,
        args.seed,
    )

    (train_loader, select_loader), bundle, metadata = load_nested_experiment(args)
    catalog_lookup, vocabulary_sizes, category_metadata, shuffle_metadata = build_catalog(
        args, metadata, bundle
    )
    set_seed(args.seed)
    model = make_model(args, metadata, bundle, catalog_lookup, vocabulary_sizes)
    initialization = audit_initial_parameters(model, args.seed)
    model = model.to(args.device)
    causal = assert_prefix_invariance(model, select_loader)
    anchor = anchor_equivalence(model, args, metadata, bundle, select_loader)
    parameters = model.parameter_breakdown()
    set_seed(args.seed)

    write_json(run_dir / "causal_invariance.json", causal)
    write_json(run_dir / "initialization_audit.json", initialization)
    if anchor is not None:
        write_json(run_dir / "anchor_equivalence.json", anchor)
    manifest = {
        "protocol": PROTOCOL_VERSION,
        "dataset": args.dataset,
        "variant": args.variant,
        "variant_spec": VARIANTS[args.variant],
        "seed": int(args.seed),
        "nested_development_only": True,
        "strict_prefix_only": True,
        "official_validation_evaluation": "not_accessed",
        "official_test_evaluation": "not_accessed",
        "static_category": category_metadata,
        "category_shuffle": shuffle_metadata,
        "catalog_vocabulary_sizes": [int(size) for size in vocabulary_sizes],
        "calibration_scale": float(args.calibration_scale),
        "parameters": parameters,
        "initial_parameter_sha256": initialization["groups"]["all"]["sha256"],
        "source_sha256": {
            "model/catalog_calibration_decomposition.py": sha256_file(
                ROOT / "SeRMS_fixed" / "model" / "catalog_calibration_decomposition.py"
            ),
            "train_catalog_calibration_decomposition_nested.py": sha256_file(Path(__file__).resolve()),
            "model/causal_core.py": sha256_file(ROOT / "SeRMS_fixed" / "model" / "causal_core.py"),
        },
        **metadata,
    }
    write_json(run_dir / "run_manifest.json", manifest)
    logging.info("Prefix=%s Anchor=%s Params=%s", causal, anchor, parameters)
    if args.audit_only:
        return

    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=4, min_lr=1e-6)
    best_score = -1.0
    best_epoch = -1
    best_metrics = None
    stale = 0
    checkpoint = run_dir / "best_model.pt"

    for epoch in range(args.epochs):
        started = time.time()
        loss = train_epoch(model, train_loader, optimizer, args.max_train_batches)
        select_metrics, _ = evaluate(model, select_loader, args.max_eval_batches)
        score = float(select_metrics["mrr"])
        scheduler.step(score)
        logging.info(
            "epoch=%d loss=%.6f select_mrr=%.6f acc1=%.6f hr20=%.6f seconds=%.1f",
            epoch,
            loss,
            score,
            select_metrics["acc@1"],
            select_metrics["hr@20"],
            time.time() - started,
        )
        if score > best_score:
            best_score = score
            best_epoch = epoch
            best_metrics = dict(select_metrics)
            stale = 0
            torch.save(
                {
                    "epoch": epoch,
                    "state_dict": model.state_dict(),
                    "metrics": select_metrics,
                    "manifest": manifest,
                },
                checkpoint,
            )
        else:
            stale += 1
            if stale >= args.patience:
                break

    completion = {
        "protocol": PROTOCOL_VERSION,
        "training_complete": True,
        "nested_development_only": True,
        "official_validation_evaluation": "not_accessed",
        "official_test_evaluation": "not_accessed",
        "dataset": args.dataset,
        "variant": args.variant,
        "seed": int(args.seed),
        "best_epoch": int(best_epoch),
        "best_nested_dev_mrr": float(best_score),
        "nested_dev_metrics": best_metrics,
        "completed_at": datetime.now().astimezone().isoformat(),
    }
    write_json(run_dir / "training_complete.json", completion)
    logging.info("Complete %s log=%s", run_dir, log_path)


if __name__ == "__main__":
    main()
