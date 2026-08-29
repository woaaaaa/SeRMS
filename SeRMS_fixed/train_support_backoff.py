"""Nested-development runner for support-adaptive geographic backoff.

This entry point deliberately reads only the original training trajectories.
The official validation and test trajectories remain unopened.  Static catalog
coordinates are read from the existing whitelisted catalog container.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import logging
import os
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import torch
import transformers
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, Subset


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import SeRMS_fixed.preprocess.load_data as preprocess  # noqa: E402
from SeRMS_fixed.model.support_backoff import (  # noqa: E402
    SupportBackoffNextPOIModel,
)
from SeRMS_fixed.train_causal_core import (  # noqa: E402
    CONFIG_PATHS,
    SPATIAL_PRECISIONS,
    assert_prefix_invariance,
    audit_spatial_lookup,
    build_geohash_prefix_lookup,
    dataset_stem,
    evaluate,
    load_config,
    set_seed,
    setup_logging,
    sha256_array,
    sha256_file,
    train_one_epoch,
    write_json,
)


PROTOCOL_VERSION = "support_backoff_nested_dev_v1"
MODEL_SCHEMA_VERSION = "support_backoff_candidate_model_v1"
SPLIT_SCHEMA_VERSION = "nested_train_tail_v1"
VARIANTS = {
    "sb_off": "off",
    "sb_single_p6": "single",
    "sb_multi_mean": "mean",
    "sb_support_backoff": "backoff",
    "sb_support_backoff_shuffled": "backoff",
}


def load_support_static_catalog(stem: str):
    """Read only catalog size and original coordinates from the test container."""

    path = ROOT / "data" / "new_datasets" / f"test_{stem}.npz"
    keys = (
        "user_cnt",
        "venue_cnt",
        "feature_lat_ori",
        "feature_lng_ori",
    )
    with np.load(path, allow_pickle=False) as archive:
        missing = [key for key in keys if key not in archive]
        if missing:
            raise KeyError(
                f"Static catalog is missing required fields: {missing}"
            )
        catalog = {
            key: np.asarray(archive[key]).copy() for key in keys
        }
    return path, catalog


def _timestamp_ns(value) -> int:
    if hasattr(value, "value"):
        return int(value.value)
    return int(np.datetime64(value, "ns").astype(np.int64))


def _indices_sha256(train_indices: Sequence[int], select_indices: Sequence[int]) -> str:
    digest = hashlib.sha256()
    digest.update(SPLIT_SCHEMA_VERSION.encode("ascii"))
    for values in (train_indices, select_indices):
        array = np.ascontiguousarray(values, dtype="<i8")
        digest.update(np.asarray([array.size], dtype="<i8").tobytes())
        digest.update(array.tobytes())
    return digest.hexdigest()


def build_nested_dev_indices(
    train_archive: Dict[str, object],
    *,
    select_fraction: float = 0.20,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, object]]:
    """Hold out each user's latest training series without splitting sessions."""

    if not 0.0 < float(select_fraction) < 0.5:
        raise ValueError("select_fraction must be in (0, 0.5)")
    users = np.asarray(train_archive["trainX_users"], dtype=np.int64)
    arrivals = train_archive["trainX_arrival_times"]
    target_lengths = np.asarray(
        train_archive["trainX_target_lengths"], dtype=np.int64
    )
    if not (len(users) == len(arrivals) == len(target_lengths)):
        raise ValueError("Nested split source arrays are not aligned")

    by_user: Dict[int, List[int]] = defaultdict(list)
    series_end = np.zeros(len(users), dtype=np.int64)
    for index, (user, timestamps) in enumerate(zip(users, arrivals)):
        if len(timestamps) < 1:
            raise ValueError(f"Series {index} has no timestamps")
        by_user[int(user)].append(int(index))
        series_end[index] = max(_timestamp_ns(value) for value in timestamps)

    train_indices: List[int] = []
    select_indices: List[int] = []
    skipped_single_series_users = 0
    boundary_violations = []
    per_user = {}
    for user in sorted(by_user):
        ordered = sorted(
            by_user[user], key=lambda index: (series_end[index], index)
        )
        total_queries = int(target_lengths[ordered].sum())
        if len(ordered) < 2:
            train_indices.extend(ordered)
            skipped_single_series_users += 1
            per_user[str(user)] = {
                "series_total": len(ordered),
                "train_series": len(ordered),
                "select_series": 0,
                "queries_total": total_queries,
                "train_queries": total_queries,
                "select_queries": 0,
            }
            continue

        desired = max(1, int(np.ceil(total_queries * float(select_fraction))))
        selected_reversed = []
        selected_queries = 0
        # Always retain at least one complete early series for training.
        for index in reversed(ordered[1:]):
            selected_reversed.append(index)
            selected_queries += int(target_lengths[index])
            if selected_queries >= desired:
                break
        selected = sorted(
            selected_reversed, key=lambda index: (series_end[index], index)
        )
        selected_set = set(selected)
        retained = [index for index in ordered if index not in selected_set]
        if not retained or not selected:
            raise RuntimeError(f"Failed to split user {user}")
        if max(series_end[retained]) > min(series_end[selected]):
            boundary_violations.append(int(user))

        train_indices.extend(retained)
        select_indices.extend(selected)
        train_queries = int(target_lengths[retained].sum())
        select_queries = int(target_lengths[selected].sum())
        per_user[str(user)] = {
            "series_total": len(ordered),
            "train_series": len(retained),
            "select_series": len(selected),
            "queries_total": total_queries,
            "train_queries": train_queries,
            "select_queries": select_queries,
        }

    train_array = np.asarray(sorted(train_indices), dtype=np.int64)
    select_array = np.asarray(sorted(select_indices), dtype=np.int64)
    if train_array.size == 0 or select_array.size == 0:
        raise RuntimeError("Nested split produced an empty arm")
    if np.intersect1d(train_array, select_array).size:
        raise RuntimeError("Nested train/select indices overlap")
    if train_array.size + select_array.size != len(users):
        raise RuntimeError("Nested split does not cover every training series")
    if boundary_violations:
        raise RuntimeError(
            f"Nested chronological boundary violations: {boundary_violations[:10]}"
        )

    train_queries = int(target_lengths[train_array].sum())
    select_queries = int(target_lengths[select_array].sum())
    manifest = {
        "schema_version": SPLIT_SCHEMA_VERSION,
        "algorithm": (
            "Per user, order complete train-series by final timestamp; move "
            "latest whole series to dev-select until at least ceil(20% of that "
            "user's original-train target queries) are held out; retain at "
            "least one earliest series in dev-train."
        ),
        "select_fraction_requested": float(select_fraction),
        "series": {
            "source_total": int(len(users)),
            "dev_train": int(train_array.size),
            "dev_select": int(select_array.size),
        },
        "queries": {
            "source_total": int(target_lengths.sum()),
            "dev_train": train_queries,
            "dev_select": select_queries,
            "select_fraction_realized": float(
                select_queries / max(int(target_lengths.sum()), 1)
            ),
        },
        "users_total": int(len(by_user)),
        "users_without_select_single_series": int(skipped_single_series_users),
        "chronological_boundary_violations": 0,
        "indices_sha256": _indices_sha256(train_array, select_array),
        "per_user": per_user,
    }
    return train_array, select_array, manifest


def build_poi_support(
    dataset, indices: Iterable[int], loc_size: int
) -> torch.Tensor:
    labels = []
    for index in indices:
        labels.extend(int(value) for value in dataset.Y_location[int(index)])
    if not labels:
        raise RuntimeError("No dev-train targets are available for support counts")
    label_tensor = torch.as_tensor(labels, dtype=torch.long)
    if int(label_tensor.min()) < 0 or int(label_tensor.max()) >= int(loc_size):
        raise ValueError("A dev-train target POI is outside the catalog")
    return torch.bincount(label_tensor, minlength=int(loc_size)).to(torch.float64)


def rank_frequency_strata(poi_support: torch.Tensor, num_strata: int) -> torch.Tensor:
    support = torch.as_tensor(poi_support, dtype=torch.float64).cpu().numpy()
    if int(num_strata) < 2:
        raise ValueError("num_strata must be at least two")
    poi_ids = np.arange(support.size, dtype=np.int64)
    order = np.lexsort((poi_ids, support))
    strata = np.empty(support.size, dtype=np.int64)
    strata[order] = np.minimum(
        (np.arange(support.size, dtype=np.int64) * int(num_strata))
        // max(support.size, 1),
        int(num_strata) - 1,
    )
    return torch.as_tensor(strata, dtype=torch.long)


def frequency_stratified_shuffle(
    spatial_lookup: torch.Tensor,
    poi_support: torch.Tensor,
    *,
    seed: int,
    num_strata: int = 10,
) -> Tuple[torch.Tensor, Dict[str, object]]:
    """Jointly permute hierarchy tuples inside train-frequency rank strata."""

    lookup = torch.as_tensor(spatial_lookup, dtype=torch.long).clone().cpu()
    support = torch.as_tensor(poi_support, dtype=torch.float64).clone().cpu()
    if lookup.ndim != 2 or lookup.size(0) != support.numel():
        raise ValueError("Lookup/support shapes are incompatible")
    strata = rank_frequency_strata(support, int(num_strata))
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))
    result = lookup.clone()
    stratum_records = []
    for stratum in range(int(num_strata)):
        members = torch.nonzero(strata == stratum, as_tuple=False).reshape(-1)
        if members.numel() <= 1:
            permutation = members
        else:
            permutation = members[
                torch.randperm(members.numel(), generator=generator)
            ]
        result[members] = lookup[permutation]
        stratum_records.append(
            {
                "stratum": stratum,
                "poi_count": int(members.numel()),
                "support_min": (
                    float(support[members].min().item())
                    if members.numel()
                    else None
                ),
                "support_max": (
                    float(support[members].max().item())
                    if members.numel()
                    else None
                ),
            }
        )
    changed = torch.any(result != lookup, dim=1)
    if int(changed.sum().item()) == 0:
        raise RuntimeError("Frequency-stratified placebo changed no assignments")
    for level in range(lookup.size(1)):
        if not torch.equal(
            torch.sort(lookup[:, level]).values,
            torch.sort(result[:, level]).values,
        ):
            raise RuntimeError("Frequency-stratified placebo changed marginals")
    metadata = {
        "algorithm": "joint_tuple_permutation_within_support_rank_strata",
        "seed": int(seed),
        "num_strata": int(num_strata),
        "assignment_changed_rows": int(changed.sum().item()),
        "assignment_changed_fraction": float(changed.double().mean().item()),
        "per_level_marginals_preserved": True,
        "strata": stratum_records,
    }
    return result, metadata


def build_level_cell_support(
    poi_support: torch.Tensor,
    spatial_lookup: torch.Tensor,
    vocab_sizes: Sequence[int],
) -> Tuple[torch.Tensor, ...]:
    poi_support = torch.as_tensor(poi_support, dtype=torch.float64).cpu()
    lookup = torch.as_tensor(spatial_lookup, dtype=torch.long).cpu()
    values = []
    for level, vocab_size in enumerate(vocab_sizes):
        support = torch.zeros(int(vocab_size), dtype=torch.float64)
        support.scatter_add_(0, lookup[:, level], poi_support)
        values.append(support)
    return tuple(values)


def audit_initial_parameters(
    model: torch.nn.Module, seed: int
) -> Dict[str, object]:
    group_hashes = {
        "all": hashlib.sha256(),
        "common": hashlib.sha256(),
        "candidate_spatial": hashlib.sha256(),
    }
    counts = {
        name: {"parameter_tensors": 0, "parameter_numel": 0}
        for name in group_hashes
    }
    records = {}
    for name, parameter in sorted(model.named_parameters()):
        array = (
            parameter.detach()
            .cpu()
            .contiguous()
            .numpy()
        )
        group = (
            "candidate_spatial"
            if name.startswith("candidate_spatial.")
            else "common"
        )
        record_hash = hashlib.sha256(array.tobytes()).hexdigest()
        record = {
            "name": name,
            "dtype": str(parameter.dtype),
            "shape": list(parameter.shape),
            "numel": int(parameter.numel()),
            "group": group,
            "sha256": record_hash,
        }
        records[name] = record
        encoded = json.dumps(
            record, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        for target in ("all", group):
            group_hashes[target].update(encoded)
            counts[target]["parameter_tensors"] += 1
            counts[target]["parameter_numel"] += int(parameter.numel())
    groups = {
        name: {**counts[name], "sha256": digest.hexdigest()}
        for name, digest in group_hashes.items()
    }
    return {
        "schema_version": "support_backoff_initial_parameter_audit_v1",
        "seed": int(seed),
        "scope": "model.named_parameters(); persistent support/lookups excluded",
        "groups": groups,
        "parameters": records,
    }


def _support_metadata(
    poi_support: torch.Tensor,
    level_cell_support: Sequence[torch.Tensor],
) -> Dict[str, object]:
    poi = torch.as_tensor(poi_support, dtype=torch.float64)
    positive = poi[poi > 0]
    levels = []
    for precision, values in zip(SPATIAL_PRECISIONS, level_cell_support):
        values = torch.as_tensor(values, dtype=torch.float64)
        positive_level = values[values > 0]
        levels.append(
            {
                "precision": int(precision),
                "cells": int(values.numel()),
                "positive_cells": int(positive_level.numel()),
                "positive_support_min": float(positive_level.min().item()),
                "positive_support_median": float(positive_level.median().item()),
                "positive_support_max": float(positive_level.max().item()),
                "sha256": sha256_array(values.numpy(), "<f8"),
            }
        )
    return {
        "poi": {
            "count": int(poi.numel()),
            "positive_count": int(positive.numel()),
            "zero_count": int((poi == 0).sum().item()),
            "positive_support_min": float(positive.min().item()),
            "positive_support_median": float(positive.median().item()),
            "positive_support_max": float(positive.max().item()),
            "sha256": sha256_array(poi.numpy(), "<f8"),
        },
        "levels": levels,
    }


def load_nested_experiment(args):
    config = load_config(CONFIG_PATHS[args.dataset])
    stem = dataset_stem(args.dataset, config)
    catalog_path, static_catalog = load_support_static_catalog(stem)
    train_path = (
        ROOT / "data" / "new_datasets" / f"train_{stem}.npz"
    )
    train_archive = dict(np.load(train_path, allow_pickle=True))
    train_indices, select_indices, split_manifest = (
        build_nested_dev_indices(
            train_archive, select_fraction=args.select_fraction
        )
    )

    loader_stdout = io.StringIO()
    with contextlib.redirect_stdout(loader_stdout):
        train_data = preprocess.load_data_from_dataset(
            "train",
            train_archive,
            args.device,
            int(static_catalog["user_cnt"]),
            int(static_catalog["venue_cnt"]),
            True,
            stem,
            str(ROOT / "data") + os.sep,
        )
    logging.debug("Train-loader diagnostics:\n%s", loader_stdout.getvalue())

    loc_size = int(static_catalog["venue_cnt"])
    user_size = int(static_catalog["user_cnt"])
    base_lookup, vocabularies, base_audit = build_geohash_prefix_lookup(
        np.asarray(static_catalog["feature_lat_ori"], dtype="<f8"),
        np.asarray(static_catalog["feature_lng_ori"], dtype="<f8"),
        precisions=SPATIAL_PRECISIONS,
    )
    vocab_sizes = tuple(len(vocabulary) for vocabulary in vocabularies)
    poi_support = build_poi_support(train_data, train_indices, loc_size)

    shuffle_metadata = None
    if args.variant == "sb_support_backoff_shuffled":
        effective_lookup, shuffle_metadata = frequency_stratified_shuffle(
            base_lookup,
            poi_support,
            seed=args.spatial_shuffle_seed,
            num_strata=args.frequency_strata,
        )
    else:
        effective_lookup = base_lookup.clone()
    effective_audit = audit_spatial_lookup(
        effective_lookup, vocabularies, precisions=SPATIAL_PRECISIONS
    )
    if not bool(effective_audit["all_rows_nested"]):
        raise RuntimeError("Effective hierarchy is not nested")

    level_cell_support = build_level_cell_support(
        poi_support, effective_lookup, vocab_sizes
    )
    support_metadata = _support_metadata(
        poi_support, level_cell_support
    )

    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(args.seed))
    dev_train_loader = DataLoader(
        Subset(train_data, train_indices.tolist()),
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=preprocess.collate_session_based,
        drop_last=False,
        generator=generator,
    )
    dev_select_loader = DataLoader(
        Subset(train_data, select_indices.tolist()),
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=preprocess.collate_session_based,
        drop_last=False,
    )

    static_catalog_hash = hashlib.sha256()
    for field, dtype in (
        ("feature_lat_ori", "<f8"),
        ("feature_lng_ori", "<f8"),
    ):
        static_catalog_hash.update(field.encode("ascii"))
        static_catalog_hash.update(
            np.ascontiguousarray(static_catalog[field], dtype=dtype).tobytes()
        )
    metadata = {
        "dataset_stem": stem,
        "loc_size": loc_size,
        "user_size": user_size,
        "train_archive": {
            "path": str(train_path.resolve()),
            "sha256": sha256_file(train_path),
        },
        "static_catalog": {
            "container": str(catalog_path.resolve()),
            "fields_read": [
                "user_cnt",
                "venue_cnt",
                "feature_lat_ori",
                "feature_lng_ori",
            ],
            "selected_fields_sha256": static_catalog_hash.hexdigest(),
            "base_lookup_audit": base_audit,
            "effective_lookup_audit": {
                key: value
                for key, value in effective_audit.items()
                if key != "vocabularies"
            },
        },
        "official_validation_trajectory_file_opened": False,
        "official_test_trajectory_fields_opened": False,
        "static_catalog_only_test_container_access": True,
        "nested_split": split_manifest,
        "support": support_metadata,
        "shuffle": shuffle_metadata,
    }
    bundle = {
        "lookup": effective_lookup,
        "unshuffled_lookup": base_lookup,
        "vocabularies": vocabularies,
        "poi_support": poi_support,
        "level_cell_support": level_cell_support,
        "train_indices": train_indices,
        "select_indices": select_indices,
    }
    return (
        (dev_train_loader, dev_select_loader),
        bundle,
        metadata,
    )


def parse_args():
    parser = argparse.ArgumentParser(
        description="Nested-dev support-adaptive spatial backoff"
    )
    parser.add_argument(
        "--dataset", required=True, choices=sorted(CONFIG_PATHS)
    )
    parser.add_argument("--device", default="cuda:3")
    parser.add_argument(
        "--backbone",
        required=True,
        choices=["gru", "transformer", "pythia"],
    )
    parser.add_argument(
        "--variant", required=True, choices=sorted(VARIANTS)
    )
    parser.add_argument(
        "--model_path",
        default=str(ROOT / "params" / "pythia-70M"),
    )
    parser.add_argument("--use_time", action="store_true")
    parser.add_argument("--use_user", action="store_true")
    parser.add_argument("--hidden_size", type=int, default=512)
    parser.add_argument("--user_dim", type=int, default=64)
    parser.add_argument("--spatial_dim", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--seed", type=int, default=202408)
    parser.add_argument("--select_fraction", type=float, default=0.20)
    parser.add_argument("--frequency_strata", type=int, default=10)
    parser.add_argument("--spatial_shuffle_seed", type=int, default=73129)
    parser.add_argument(
        "--output_dir",
        default=str(
            ROOT
            / "SeRMS_fixed"
            / "causal_runs"
            / "support_backoff_nested_dev_v1"
        ),
    )
    parser.add_argument("--run_name", default=None)
    parser.add_argument("--max_train_batches", type=int, default=None)
    parser.add_argument("--max_eval_batches", type=int, default=None)
    parser.add_argument("--audit_only", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    run_name = args.run_name or f"{args.backbone}_{args.variant}"
    run_dir = (
        Path(args.output_dir)
        / args.dataset
        / run_name
        / f"seed_{args.seed}"
    )
    if (run_dir / "training_complete.json").exists():
        raise FileExistsError(
            f"Completed nested-dev run already exists: {run_dir}"
        )
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = setup_logging(run_dir)
    diagnostic_only = bool(
        args.audit_only
        or args.max_train_batches is not None
        or args.max_eval_batches is not None
    )
    logging.info(
        "Protocol=%s dataset=%s backbone=%s variant=%s seed=%d",
        PROTOCOL_VERSION,
        args.dataset,
        args.backbone,
        args.variant,
        args.seed,
    )
    if diagnostic_only:
        logging.warning(
            "DIAGNOSTIC ONLY: batch limits/audit mode are active"
        )

    (
        (dev_train_loader, dev_select_loader),
        bundle,
        metadata,
    ) = load_nested_experiment(args)
    category_lookup = torch.zeros(
        metadata["loc_size"], dtype=torch.long
    )
    set_seed(args.seed)
    model = SupportBackoffNextPOIModel(
        loc_size=metadata["loc_size"],
        user_size=metadata["user_size"],
        category_lookup=category_lookup,
        num_categories=1,
        backbone=args.backbone,
        model_path=args.model_path,
        hidden_size=args.hidden_size,
        user_dim=args.user_dim,
        category_dim=1,
        category_fusion="none",
        spatial_lookup=bundle["lookup"],
        spatial_vocab_sizes=tuple(
            len(vocabulary) for vocabulary in bundle["vocabularies"]
        ),
        poi_support=bundle["poi_support"],
        level_cell_support=bundle["level_cell_support"],
        candidate_spatial_mode=VARIANTS[args.variant],
        spatial_dim=args.spatial_dim,
        use_time=args.use_time,
        use_user=args.use_user,
        time_vocab_size=48,
        dropout=args.dropout,
    )
    initialization = audit_initial_parameters(model, args.seed)
    model = model.to(args.device)
    set_seed(args.seed)
    parameters = model.parameter_breakdown()
    candidate_audit = model.candidate_spatial.audit_summary()

    np.savez_compressed(
        run_dir / "nested_split_indices.npz",
        dev_train_indices=bundle["train_indices"],
        dev_select_indices=bundle["select_indices"],
    )
    np.savez_compressed(
        run_dir / "support_bundle.npz",
        spatial_lookup=bundle["lookup"].cpu().numpy(),
        spatial_lookup_unshuffled=bundle[
            "unshuffled_lookup"
        ].cpu().numpy(),
        poi_support=bundle["poi_support"].cpu().numpy(),
        candidate_level_weights=model.candidate_spatial
        .candidate_level_weights.cpu().numpy(),
        candidate_poi_scale=model.candidate_spatial
        .candidate_poi_scale.cpu().numpy(),
        **{
            f"cell_support_p{precision}": support.cpu().numpy()
            for precision, support in zip(
                SPATIAL_PRECISIONS, bundle["level_cell_support"]
            )
        },
    )
    write_json(
        run_dir / "spatial_vocabularies.json",
        {
            "precisions": list(SPATIAL_PRECISIONS),
            "id_to_prefix": [
                list(vocabulary)
                for vocabulary in bundle["vocabularies"]
            ],
        },
    )
    write_json(run_dir / "initialization_audit.json", initialization)
    write_json(run_dir / "candidate_spatial_audit.json", candidate_audit)

    resolved_config = {
        "schema_version": MODEL_SCHEMA_VERSION,
        "backbone": args.backbone,
        "candidate_spatial_mode": VARIANTS[args.variant],
        "spatial_precisions": list(SPATIAL_PRECISIONS),
        "spatial_vocab_sizes": [
            len(vocabulary) for vocabulary in bundle["vocabularies"]
        ],
        "spatial_dim": int(args.spatial_dim),
        "use_time": bool(args.use_time),
        "use_user": bool(args.use_user),
        "dropout": float(args.dropout),
    }
    manifest = {
        "protocol": PROTOCOL_VERSION,
        "strict_prefix_only": True,
        "nested_development_only": True,
        "diagnostic_only": diagnostic_only,
        "command": sys.argv,
        "dataset": args.dataset,
        "backbone": args.backbone,
        "variant": args.variant,
        "candidate_spatial_mode": VARIANTS[args.variant],
        "seed": int(args.seed),
        "selection_metric": "mrr",
        "optimizer": {
            "name": "AdamW",
            "lr": float(args.lr),
            "weight_decay": float(args.weight_decay),
            "batch_size": int(args.batch_size),
            "epochs": int(args.epochs),
            "patience": int(args.patience),
        },
        "parameters": parameters,
        "initial_parameter_sha256": initialization["groups"]["all"][
            "sha256"
        ],
        "candidate_spatial_audit": candidate_audit,
        "source_sha256": {
            "model/causal_core.py": sha256_file(
                ROOT / "SeRMS_fixed" / "model" / "causal_core.py"
            ),
            "model/support_backoff.py": sha256_file(
                ROOT / "SeRMS_fixed" / "model" / "support_backoff.py"
            ),
            "train_support_backoff.py": sha256_file(
                Path(__file__).resolve()
            ),
        },
        "software": {
            "python": sys.version,
            "torch": torch.__version__,
            "transformers": transformers.__version__,
        },
        "resolved_model_config": resolved_config,
        "diagnostic_limits": {
            "max_train_batches": args.max_train_batches,
            "max_eval_batches": args.max_eval_batches,
        },
        **metadata,
    }
    write_json(run_dir / "run_manifest.json", manifest)

    causal_audit = assert_prefix_invariance(
        model, dev_select_loader
    )
    write_json(run_dir / "causal_invariance.json", causal_audit)
    logging.info("Prefix-invariance hard gate passed")
    logging.info("Parameters=%s", parameters)
    logging.info("Candidate spatial audit=%s", candidate_audit)
    if args.audit_only:
        logging.info("Audit-only run completed: %s", run_dir)
        return

    optimizer = AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=5,
        min_lr=1e-6,
    )
    best_score = float("-inf")
    best_epoch = -1
    best_metrics = None
    stale_epochs = 0
    checkpoint_path = run_dir / "best_model.pt"
    for epoch in range(args.epochs):
        start = time.time()
        train_loss = train_one_epoch(
            model, dev_train_loader, optimizer, args.max_train_batches
        )
        select_metrics, _ = evaluate(
            model, dev_select_loader, args.max_eval_batches
        )
        score = float(select_metrics["mrr"])
        scheduler.step(score)
        logging.info(
            "epoch=%d loss=%.6f select_mrr=%.6f select_acc@1=%.6f "
            "select_hr@20=%.6f lr=%.3g seconds=%.1f",
            epoch,
            train_loss,
            select_metrics["mrr"],
            select_metrics["acc@1"],
            select_metrics["hr@20"],
            optimizer.param_groups[0]["lr"],
            time.time() - start,
        )
        if score > best_score:
            best_score = score
            best_epoch = epoch
            best_metrics = dict(select_metrics)
            stale_epochs = 0
            torch.save(
                {
                    "epoch": epoch,
                    "state_dict": model.state_dict(),
                    "nested_dev_metrics": select_metrics,
                    "manifest": manifest,
                },
                checkpoint_path,
            )
        else:
            stale_epochs += 1
            if stale_epochs >= args.patience:
                logging.info(
                    "Early stopping after %d stale epochs", stale_epochs
                )
                break
    if best_metrics is None or best_epoch < 0:
        raise RuntimeError("Training produced no checkpoint")

    write_json(run_dir / "nested_dev_metrics.json", best_metrics)
    checkpoint_sha = sha256_file(checkpoint_path)
    manifest["selected_checkpoint"] = {
        "filename": checkpoint_path.name,
        "sha256": checkpoint_sha,
    }
    write_json(run_dir / "run_manifest.json", manifest)
    completion = {
        "protocol": PROTOCOL_VERSION,
        "training_complete": True,
        "nested_development_only": True,
        "diagnostic_only": diagnostic_only,
        "official_validation_evaluation": "not_accessed",
        "official_test_evaluation": "not_accessed",
        "dataset": args.dataset,
        "backbone": args.backbone,
        "variant": args.variant,
        "candidate_spatial_mode": VARIANTS[args.variant],
        "seed": int(args.seed),
        "best_epoch": int(best_epoch),
        "best_nested_dev_mrr": float(best_score),
        "nested_dev_metrics": best_metrics,
        "checkpoint": checkpoint_path.name,
        "checkpoint_sha256": checkpoint_sha,
        "completed_at": datetime.now().astimezone().isoformat(),
    }
    write_json(run_dir / "training_complete.json", completion)
    logging.info(
        "Nested-dev training complete: %s (log=%s)", run_dir, log_path
    )


if __name__ == "__main__":
    main()
