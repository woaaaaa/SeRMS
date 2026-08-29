"""Train the strictly autoregressive SeRMS causal-core controls.

The legacy training entry point mixes several experimental modules and is kept
only for historical reproducibility.  This runner deliberately exposes a small
set of auditable variants:

* ``id``: POI sequence backbone, without category input;
* ``cat_add``: the same backbone plus naive point-wise category addition;
* ``cat_gate``: the same category representation plus a scalar residual gate;
* ``cat_gate_shuffled``: a category-assignment placebo preserving marginals.
* ``geo_off_matched``: a parameter-matched zero-residual spatial control;
* ``geo_single_p6``: one static geohash-prefix level (precision 6);
* ``geo_multi_mean``: equal fusion of precisions 4/5/6;
* ``geo_multi_attn``: input-conditioned fusion of precisions 4/5/6; and
* ``geo_multi_attn_shuffled``: a joint POI-to-prefix-tuple placebo.

The ``gru``, ``transformer`` and ``pythia`` backbones all use prefix-only
representations.  Metrics are computed over the full candidate set; ``mrr`` is
exact full-ranking MRR and ``mrr@20`` is reported separately.
"""

from __future__ import annotations

import argparse
import configparser
import contextlib
import hashlib
import io
import json
import logging
import os
import random
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import torch
import transformers
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, Dataset


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from SeRMS_fixed.model.causal_core import (  # noqa: E402
    CausalNextPOIModel,
    shuffle_category_lookup,
    shuffle_spatial_lookup,
)
import SeRMS_fixed.preprocess.load_data as preprocess  # noqa: E402


CONFIG_PATHS = {
    "www_TKY": ROOT / "config" / "MobilityLLM_tky_POI.conf",
    "www_WEE": ROOT / "config" / "MobilityLLM_wee_POI.conf",
    "www_BKC": ROOT / "config" / "MobilityLLM_bkc_POI.conf",
    "www_GOW": ROOT / "config" / "MobilityLLM_gow_POI.conf",
}

# v3 adds true geohash-prefix cell lookups and exactly parameter-matched
# catalog-only hierarchical spatial controls.
PROTOCOL_VERSION = "causal_core_v3"
MODEL_CONFIG_SCHEMA_VERSION = "causal_next_poi_model_v2"
V4_PROTOCOL_VERSION = "causal_core_v4"
V4_MODEL_CONFIG_SCHEMA_VERSION = "causal_next_poi_model_v3"
SPATIAL_PRECISIONS = (4, 5, 6)
GEOHASH_ALPHABET = "0123456789bcdefghjkmnpqrstuvwxyz"
SPATIAL_VARIANTS = {
    "geo_off_matched",
    "geo_single_p6",
    "geo_multi_mean",
    "geo_multi_attn",
    "geo_multi_attn_shuffled",
}
SPATIAL_V4_VARIANTS = {
    "geo_v4_off_matched",
    "geo_v4_single_p6",
    "geo_v4_multi_mean",
    "geo_v4_multi_mean_shuffled",
}


QUERY_IDENTITY_SCHEMA = {
    "version": "causal_core_query_identity_v1",
    "query_id": "causal-q1|<dataset>|test|<test_file_sha256>|<series_id>|<absolute_target_position>",
    "query_identity_sha256": (
        "SHA256(64 ASCII bytes of lowercase test_file_sha256, with no delimiter, || "
        "C-order little-endian "
        "int64[N,3] rows of (series_id, absolute_target_position, label))"
    ),
    "position_indexing": "zero_based",
}


class IndexedSeriesDataset(Dataset):
    """Expose a stable original series index without changing sample values."""

    def __init__(self, dataset):
        self.dataset = dataset

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int):
        return int(index), self.dataset[index]


def collate_indexed_session_based(batch):
    """Run the legacy collator and retain indices after its stable length sort."""

    ordered = sorted(batch, key=lambda entry: len(entry[1][0]), reverse=True)
    collated = preprocess.collate_session_based([sample for _, sample in ordered])
    collated.series_ids = torch.as_tensor(
        [series_id for series_id, _ in ordered], dtype=torch.long
    )
    return collated


def set_seed(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_config(path: Path) -> Dict[str, object]:
    parser = configparser.ConfigParser()
    parser.read(path)
    result: Dict[str, object] = {}
    for section in ("Data", "Model", "Training"):
        if section not in parser:
            continue
        for key, raw in parser[section].items():
            value: object = raw
            for caster in (int, float):
                try:
                    value = caster(raw)
                    break
                except ValueError:
                    pass
            result[key] = value
    return result


def dataset_stem(dataset: str, config: Dict[str, object]) -> str:
    return (
        f"{dataset}_{int(config.get('max_his_period_days', 120))}H"
        f"{int(config.get('max_merge_seconds_limit', 10800))}M"
        f"{int(config.get('max_delta_mins', 1440))}d"
        f"{int(config.get('min_session_mins', 1440))}s"
        f"{int(config.get('least_disuser_count', 10))}P"
        f"{int(config.get('least_checkins_count', 10))}U"
    )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def standard_geohash(latitude: float, longitude: float, precision: int = 12) -> str:
    """Encode one coordinate with the standard base32 geohash algorithm."""

    latitude = float(latitude)
    longitude = float(longitude)
    precision = int(precision)
    if not np.isfinite(latitude) or not np.isfinite(longitude):
        raise ValueError("Geohash coordinates must be finite")
    if not -90.0 <= latitude <= 90.0:
        raise ValueError("Latitude must be in [-90, 90]")
    if not -180.0 <= longitude <= 180.0:
        raise ValueError("Longitude must be in [-180, 180]")
    if precision < 1:
        raise ValueError("Geohash precision must be positive")

    latitude_interval = [-90.0, 90.0]
    longitude_interval = [-180.0, 180.0]
    bit_masks = (16, 8, 4, 2, 1)
    bit_index = 0
    character = 0
    even_bit = True
    encoded = []
    while len(encoded) < precision:
        if even_bit:
            midpoint = 0.5 * sum(longitude_interval)
            if longitude >= midpoint:
                character |= bit_masks[bit_index]
                longitude_interval[0] = midpoint
            else:
                longitude_interval[1] = midpoint
        else:
            midpoint = 0.5 * sum(latitude_interval)
            if latitude >= midpoint:
                character |= bit_masks[bit_index]
                latitude_interval[0] = midpoint
            else:
                latitude_interval[1] = midpoint
        even_bit = not even_bit
        if bit_index < 4:
            bit_index += 1
        else:
            encoded.append(GEOHASH_ALPHABET[character])
            bit_index = 0
            character = 0
    return "".join(encoded)


def sha256_array(values, dtype) -> str:
    """Hash a shape-qualified, canonical-endian contiguous numeric array."""

    array = np.ascontiguousarray(np.asarray(values, dtype=dtype))
    digest = hashlib.sha256()
    digest.update(np.asarray(array.shape, dtype="<i8").tobytes(order="C"))
    digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


def audit_initial_parameters(model: torch.nn.Module, seed: int) -> Dict[str, object]:
    """Hash initial named parameters without including lookup buffers."""

    parameter_records = {}
    group_digests = {
        "all": hashlib.sha256(),
        "common": hashlib.sha256(),
        "spatial": hashlib.sha256(),
    }
    group_counts = {
        name: {"parameter_tensors": 0, "parameter_numel": 0}
        for name in group_digests
    }

    for name, parameter in model.named_parameters():
        tensor = parameter.detach().cpu().contiguous()
        raw = tensor.reshape(-1).view(torch.uint8).numpy().tobytes(order="C")
        metadata = {
            "name": name,
            "dtype": str(tensor.dtype),
            "shape": [int(value) for value in tensor.shape],
            "numel": int(tensor.numel()),
        }
        encoded_metadata = json.dumps(
            metadata, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        record_digest = hashlib.sha256()
        record_digest.update(len(encoded_metadata).to_bytes(8, "little"))
        record_digest.update(encoded_metadata)
        record_digest.update(raw)
        parameter_records[name] = {
            **metadata,
            "sha256": record_digest.hexdigest(),
            "group": "spatial" if name.startswith("spatial_fusion.") else "common",
        }

        groups = ["all", parameter_records[name]["group"]]
        for group in groups:
            group_digests[group].update(len(encoded_metadata).to_bytes(8, "little"))
            group_digests[group].update(encoded_metadata)
            group_digests[group].update(raw)
            group_counts[group]["parameter_tensors"] += 1
            group_counts[group]["parameter_numel"] += int(tensor.numel())

    return {
        "schema_version": "initial_parameter_audit_v1",
        "seed": int(seed),
        "scope": "model.named_parameters() only; persistent lookup buffers excluded",
        "hash_encoding": (
            "SHA256(repeated uint64-le metadata_length || canonical JSON(name,dtype,shape,numel) "
            "|| contiguous raw tensor bytes), named_parameters iteration order"
        ),
        "groups": {
            group: {
                **group_counts[group],
                "sha256": digest.hexdigest(),
            }
            for group, digest in group_digests.items()
        },
        "parameters": parameter_records,
    }


def _spatial_vocabulary_sha256(prefixes: Sequence[str]) -> str:
    payload = json.dumps(list(prefixes), ensure_ascii=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("ascii")).hexdigest()


def audit_spatial_lookup(
    spatial_lookup: torch.Tensor,
    vocabularies: Sequence[Sequence[str]],
    precisions: Sequence[int] = SPATIAL_PRECISIONS,
) -> Dict[str, object]:
    """Audit cell marginals and prefix-parent consistency for one lookup."""

    lookup = torch.as_tensor(spatial_lookup, dtype=torch.long).cpu().numpy()
    precisions = tuple(int(value) for value in precisions)
    vocabularies = tuple(tuple(str(prefix) for prefix in vocab) for vocab in vocabularies)
    if lookup.ndim != 2 or lookup.shape[1] != len(precisions):
        raise ValueError("Spatial lookup shape does not match configured precisions")
    if len(vocabularies) != len(precisions):
        raise ValueError("Spatial vocabulary count does not match configured precisions")

    occupancy = []
    vocabulary_audit = []
    for level, (precision, vocabulary) in enumerate(zip(precisions, vocabularies)):
        if not vocabulary:
            raise ValueError(f"Empty spatial vocabulary at precision {precision}")
        if any(len(prefix) != precision for prefix in vocabulary):
            raise ValueError(f"Invalid prefix length at precision {precision}")
        ids = lookup[:, level]
        if ids.size and (ids.min() < 0 or ids.max() >= len(vocabulary)):
            raise ValueError(f"Out-of-range spatial cell ID at precision {precision}")
        counts = np.bincount(ids, minlength=len(vocabulary)).astype(np.int64)
        singleton_cells = int(np.count_nonzero(counts == 1))
        occupancy.append(
            {
                "precision": precision,
                "cell_count": int(len(vocabulary)),
                "occupied_cell_count": int(np.count_nonzero(counts)),
                "min_pois_per_cell": int(counts.min()),
                "max_pois_per_cell": int(counts.max()),
                "mean_pois_per_cell": float(counts.mean()),
                "median_pois_per_cell": float(np.median(counts)),
                "p90_pois_per_cell": float(np.percentile(counts, 90)),
                "singleton_cell_count": singleton_cells,
                "singleton_cell_fraction": float(singleton_cells / len(vocabulary)),
                "pois_in_singleton_cells": singleton_cells,
                "poi_singleton_fraction": float(singleton_cells / max(lookup.shape[0], 1)),
                "marginal_counts_sha256": sha256_array(counts, "<i8"),
            }
        )
        vocabulary_audit.append(
            {
                "precision": precision,
                "size": int(len(vocabulary)),
                "sha256": _spatial_vocabulary_sha256(vocabulary),
                "id_to_prefix": list(vocabulary),
            }
        )

    parent_child = []
    all_rows_nested = True
    for child_level in range(1, len(precisions)):
        parent_level = child_level - 1
        child_to_parent = {}
        prefix_consistent = True
        for row in range(lookup.shape[0]):
            parent_id = int(lookup[row, parent_level])
            child_id = int(lookup[row, child_level])
            existing = child_to_parent.setdefault(child_id, parent_id)
            if existing != parent_id:
                prefix_consistent = False
            parent_prefix = vocabularies[parent_level][parent_id]
            child_prefix = vocabularies[child_level][child_id]
            if not child_prefix.startswith(parent_prefix):
                prefix_consistent = False
        unique_parent_per_child = len(child_to_parent) == len(vocabularies[child_level])
        valid = bool(prefix_consistent and unique_parent_per_child)
        all_rows_nested = all_rows_nested and valid
        parent_child.append(
            {
                "parent_precision": precisions[parent_level],
                "child_precision": precisions[child_level],
                "child_cell_count": int(len(vocabularies[child_level])),
                "mapped_child_cell_count": int(len(child_to_parent)),
                "unique_parent_per_child": bool(unique_parent_per_child),
                "prefix_consistent": bool(prefix_consistent),
                "valid": valid,
            }
        )
    if not all_rows_nested:
        raise ValueError("Spatial lookup fails geohash prefix nesting audit")

    return {
        "lookup_sha256": sha256_array(lookup, "<i8"),
        "lookup_shape": [int(value) for value in lookup.shape],
        "precisions": list(precisions),
        "vocab_sizes": [len(vocabulary) for vocabulary in vocabularies],
        "vocabularies": vocabulary_audit,
        "occupancy": occupancy,
        "parent_child": parent_child,
        "all_rows_nested": bool(all_rows_nested),
    }


def build_geohash_prefix_lookup(
    feature_lat_ori,
    feature_lng_ori,
    precisions: Sequence[int] = SPATIAL_PRECISIONS,
) -> Tuple[torch.Tensor, Tuple[Tuple[str, ...], ...], Dict[str, object]]:
    """Build true hierarchical cells from static catalog coordinates only."""

    latitudes = np.asarray(feature_lat_ori, dtype="<f8").reshape(-1)
    longitudes = np.asarray(feature_lng_ori, dtype="<f8").reshape(-1)
    precisions = tuple(int(value) for value in precisions)
    if latitudes.shape != longitudes.shape or latitudes.size < 1:
        raise ValueError("Static latitude/longitude catalogs must be non-empty and aligned")
    if sorted(set(precisions)) != list(precisions):
        raise ValueError("Geohash precisions must be strictly increasing and unique")

    max_precision = max(precisions)
    codes = [
        standard_geohash(latitude, longitude, max_precision)
        for latitude, longitude in zip(latitudes, longitudes)
    ]
    lookup_columns = []
    vocabularies = []
    for precision in precisions:
        prefixes = np.asarray([code[:precision] for code in codes])
        vocabulary, inverse = np.unique(prefixes, return_inverse=True)
        vocabularies.append(tuple(str(prefix) for prefix in vocabulary.tolist()))
        lookup_columns.append(inverse.astype(np.int64, copy=False))
    lookup = np.stack(lookup_columns, axis=1).astype(np.int64, copy=False)
    lookup_tensor = torch.as_tensor(lookup, dtype=torch.long)
    vocabulary_tuple = tuple(vocabularies)
    audit = audit_spatial_lookup(lookup_tensor, vocabulary_tuple, precisions)
    coordinates = np.column_stack([latitudes, longitudes]).astype("<f8", copy=False)
    audit.update(
        {
            "source": "static_catalog_feature_lat_ori_feature_lng_ori",
            "coordinate_sha256": sha256_array(coordinates, "<f8"),
            "coordinate_hash_schema": "SHA256(shape<int64-le> || [lat,lng]<float64-le,C-order>)",
            "num_catalog_pois": int(latitudes.size),
        }
    )
    return lookup_tensor, vocabulary_tuple, audit


def load_static_catalog(stem: str) -> Tuple[Path, Dict[str, object]]:
    """Read only whitelisted static fields from the test-archive container."""

    path = ROOT / "data" / "new_datasets" / f"test_{stem}.npz"
    keys = (
        "user_cnt",
        "venue_cnt",
        "feature_category",
        "feature_lat",
        "feature_lng",
        "feature_lat_ori",
        "feature_lng_ori",
        "category_cnt",
    )
    with np.load(path, allow_pickle=False) as archive:
        missing = [key for key in keys if key not in archive]
        if missing:
            raise KeyError(f"Static catalog is missing required fields: {missing}")
        catalog = {key: np.asarray(archive[key]).copy() for key in keys}
    return path, catalog


def build_geogrid_lookup(
    feature_lat: torch.Tensor,
    feature_lng: torch.Tensor,
    bins_lat: int,
    bins_lng: int,
) -> Tuple[torch.Tensor, int]:
    """Build a purely static geographic-region proxy for category-free data."""

    lat = torch.as_tensor(feature_lat).reshape(-1).to(torch.float64).cpu().numpy()
    lng = torch.as_tensor(feature_lng).reshape(-1).to(torch.float64).cpu().numpy()
    lat_span = max(float(lat.max() - lat.min()), 1e-12)
    lng_span = max(float(lng.max() - lng.min()), 1e-12)
    lat_id = np.floor((lat - lat.min()) / lat_span * int(bins_lat)).astype(np.int64)
    lng_id = np.floor((lng - lng.min()) / lng_span * int(bins_lng)).astype(np.int64)
    lat_id = np.clip(lat_id, 0, int(bins_lat) - 1)
    lng_id = np.clip(lng_id, 0, int(bins_lng) - 1)
    raw = lat_id * int(bins_lng) + lng_id
    _, lookup = np.unique(raw, return_inverse=True)
    return torch.as_tensor(lookup, dtype=torch.long), int(lookup.max()) + 1


def _load_train_val_without_test_trajectories(
    args, stem: str, static_catalog: Dict[str, object]
):
    """Load training/validation plus static catalog fields, but no test series.

    The legacy convenience loader constructs all three datasets at once.  A
    deferred-test run must not materialize test trajectories, so this branch
    calls the same split loader for train and validation only.  Catalog fields
    (venue count, user count, category, and coordinates) still come from the
    test archive because that is where the preprocessing pipeline stores them.
    """

    data_dir = ROOT / "data" / "new_datasets"
    train_path = data_dir / f"train_{stem}.npz"
    val_path = data_dir / f"val_{stem}.npz"
    train_archive = dict(np.load(train_path, allow_pickle=True))
    val_archive = dict(np.load(val_path, allow_pickle=True))
    user_count = int(static_catalog["user_cnt"])
    venue_count = int(static_catalog["venue_cnt"])

    train_data = preprocess.load_data_from_dataset(
        "train",
        train_archive,
        args.device,
        user_count,
        venue_count,
        True,
        stem,
        str(ROOT / "data") + os.sep,
    )
    val_data = preprocess.load_data_from_dataset(
        "val",
        val_archive,
        args.device,
        user_count,
        venue_count,
        True,
        stem,
        str(ROOT / "data") + os.sep,
    )
    return train_data, val_data


def load_experiment_data(args, include_test: bool = True):
    config = load_config(CONFIG_PATHS[args.dataset])
    stem = dataset_stem(args.dataset, config)
    catalog_path, static_catalog = load_static_catalog(stem)
    # The legacy loader prints complete example trajectories.  Capture that
    # diagnostic output so clean experiment logs stay compact and auditable.
    loader_stdout = io.StringIO()
    with contextlib.redirect_stdout(loader_stdout):
        if include_test:
            (
                train_data,
                val_data,
                test_data,
                _legacy_feature_category,
                _legacy_feature_lat,
                _legacy_feature_lng,
                _lat_n,
                _lng_n,
                _legacy_category_count,
                _category_vector,
            ) = preprocess.load_dataset_for_MobilityLLM(
                stem,
                save_split=True,
                data_root=str(ROOT / "data") + os.sep,
                device=args.device,
            )
        else:
            train_data, val_data = _load_train_val_without_test_trajectories(
                args, stem, static_catalog
            )
            test_data = None
    logging.debug("Legacy loader diagnostics:\n%s", loader_stdout.getvalue())

    feature_category = torch.as_tensor(
        static_catalog["feature_category"], dtype=torch.long
    )
    feature_lat = torch.as_tensor(static_catalog["feature_lat"], dtype=torch.long)
    feature_lng = torch.as_tensor(static_catalog["feature_lng"], dtype=torch.long)
    feature_lat_ori = np.asarray(static_catalog["feature_lat_ori"], dtype="<f8")
    feature_lng_ori = np.asarray(static_catalog["feature_lng_ori"], dtype="<f8")
    raw_category_count = int(static_catalog["category_cnt"])

    real_lookup = torch.as_tensor(feature_category, dtype=torch.long).reshape(-1).cpu()
    has_real_categories = int(raw_category_count) > 1 and int(torch.unique(real_lookup).numel()) > 1

    if args.category_source == "real" and not has_real_categories:
        raise ValueError(f"{args.dataset} has no non-degenerate real category mapping")

    use_real = args.category_source == "real" or (
        args.category_source == "auto" and has_real_categories
    )
    if use_real:
        category_lookup = real_lookup
        category_count = int(category_lookup.max().item()) + 1
        category_source = "static_real_category"
        category_provenance = f"test_{stem}.npz::feature_category (static venue catalog metadata)"
    else:
        category_lookup, category_count = build_geogrid_lookup(
            feature_lat,
            feature_lng,
            bins_lat=args.pseudo_bins_lat,
            bins_lng=args.pseudo_bins_lng,
        )
        category_source = f"static_geogrid_{args.pseudo_bins_lat}x{args.pseudo_bins_lng}"
        category_provenance = f"test_{stem}.npz::feature_lat/feature_lng (static venue catalog metadata)"

    if args.variant == "cat_gate_shuffled":
        category_lookup = shuffle_category_lookup(category_lookup, args.category_shuffle_seed)

    spatial_bundle = None
    spatial_mode = variant_spatial_fusion(args.variant)
    spatial_metadata = {
        "spatial_fusion": spatial_mode,
        "spatial_parameterization": variant_spatial_parameterization(args.variant),
        "spatial_catalog": None,
    }
    if spatial_mode != "none":
        unshuffled_spatial_lookup, vocabularies, base_spatial_audit = (
            build_geohash_prefix_lookup(
                feature_lat_ori,
                feature_lng_ori,
                precisions=SPATIAL_PRECISIONS,
            )
        )
        if int(unshuffled_spatial_lookup.size(0)) != int(static_catalog["venue_cnt"]):
            raise ValueError("Static spatial lookup does not align with the POI catalog")
        shuffled = args.variant in {
            "geo_multi_attn_shuffled",
            "geo_v4_multi_mean_shuffled",
        }
        effective_spatial_lookup = (
            shuffle_spatial_lookup(unshuffled_spatial_lookup, args.spatial_shuffle_seed)
            if shuffled
            else unshuffled_spatial_lookup.clone()
        )
        effective_spatial_audit = audit_spatial_lookup(
            effective_spatial_lookup,
            vocabularies,
            precisions=SPATIAL_PRECISIONS,
        )
        base_marginal_hashes = [
            item["marginal_counts_sha256"] for item in base_spatial_audit["occupancy"]
        ]
        effective_marginal_hashes = [
            item["marginal_counts_sha256"]
            for item in effective_spatial_audit["occupancy"]
        ]
        marginals_preserved = base_marginal_hashes == effective_marginal_hashes
        changed_rows = int(
            torch.any(effective_spatial_lookup != unshuffled_spatial_lookup, dim=1)
            .sum()
            .item()
        )
        if not marginals_preserved:
            raise ValueError("Spatial placebo changed a per-level marginal")
        if shuffled and changed_rows == 0:
            raise ValueError("Spatial placebo did not change any POI assignment")

        # The base audit owns the full ID-to-prefix vocabularies.  The effective
        # audit repeats only assignment-dependent summaries to keep manifests
        # readable while retaining all hashes and nesting checks.
        effective_summary = {
            key: value
            for key, value in effective_spatial_audit.items()
            if key != "vocabularies"
        }
        spatial_metadata = {
            "spatial_fusion": spatial_mode,
            "spatial_parameterization": variant_spatial_parameterization(args.variant),
            "spatial_catalog": {
                **base_spatial_audit,
                "provenance": (
                    f"{catalog_path.name}::feature_lat_ori/feature_lng_ori "
                    "(whitelisted static venue catalog metadata only)"
                ),
                "archive_container": str(catalog_path.resolve()),
                "archive_fields_read": [
                    "user_cnt",
                    "venue_cnt",
                    "feature_category",
                    "feature_lat",
                    "feature_lng",
                    "feature_lat_ori",
                    "feature_lng_ori",
                    "category_cnt",
                ],
                "geohash_algorithm": "standard_base32_geohash",
                "legacy_X_or_Y_geohash_used_by_spatial_lookup_or_model": False,
                "effective_lookup": effective_summary,
                "joint_row_shuffle": bool(shuffled),
                "shuffle_seed": int(args.spatial_shuffle_seed) if shuffled else None,
                "assignment_changed_rows": changed_rows,
                "assignment_changed_fraction": float(
                    changed_rows / max(unshuffled_spatial_lookup.size(0), 1)
                ),
                "per_level_marginals_preserved": bool(marginals_preserved),
                "prefix_nesting_preserved": bool(
                    effective_spatial_audit["all_rows_nested"]
                ),
            },
        }
        spatial_bundle = {
            "lookup": effective_spatial_lookup,
            "unshuffled_lookup": unshuffled_spatial_lookup,
            "vocabularies": vocabularies,
        }

    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(args.seed))
    collate = preprocess.collate_session_based
    train_loader = DataLoader(
        train_data,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate,
        drop_last=False,
        generator=generator,
    )
    val_loader = DataLoader(
        val_data,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate,
        drop_last=False,
    )
    test_loader = None
    if test_data is not None:
        test_loader = DataLoader(
            IndexedSeriesDataset(test_data),
            batch_size=args.batch_size,
            shuffle=False,
            collate_fn=collate_indexed_session_based,
            drop_last=False,
        )
    loaders = (train_loader, val_loader, test_loader)

    data_files = {
        split: ROOT / "data" / "new_datasets" / f"{split}_{stem}.npz"
        for split in ("train", "val", "test", "category")
    }
    metadata = {
        "dataset_stem": stem,
        "category_source": category_source,
        "category_provenance": category_provenance,
        "category_count": category_count,
        "loc_size": int(train_data.venue_cnt),
        "user_size": int(train_data.user_cnt),
        "query_counts": {
            "train": int(train_data.real_length()),
            "val": int(val_data.real_length()),
            "test": int(test_data.real_length()) if test_data is not None else None,
        },
        "data_sha256": {name: sha256_file(path) for name, path in data_files.items()},
        **spatial_metadata,
    }
    return loaders, category_lookup, spatial_bundle, metadata


def variant_fusion(variant: str) -> str:
    if variant == "id" or variant in SPATIAL_VARIANTS or variant in SPATIAL_V4_VARIANTS:
        return "none"
    if variant == "cat_add":
        return "add"
    if variant in {"cat_gate", "cat_gate_shuffled"}:
        return "gate"
    raise ValueError(f"Unknown variant: {variant}")


def variant_spatial_fusion(variant: str) -> str:
    if variant in {"geo_off_matched", "geo_v4_off_matched"}:
        return "off"
    if variant in {"geo_single_p6", "geo_v4_single_p6"}:
        return "single"
    if variant in {
        "geo_multi_mean",
        "geo_v4_multi_mean",
        "geo_v4_multi_mean_shuffled",
    }:
        return "mean"
    if variant in {"geo_multi_attn", "geo_multi_attn_shuffled"}:
        return "attn"
    if variant in {"id", "cat_add", "cat_gate", "cat_gate_shuffled"}:
        return "none"
    raise ValueError(f"Unknown variant: {variant}")


def variant_spatial_parameterization(variant: str) -> str:
    if variant in SPATIAL_V4_VARIANTS:
        return "fixed"
    return "attention"


def protocol_version_for_variant(variant: str) -> str:
    return V4_PROTOCOL_VERSION if variant in SPATIAL_V4_VARIANTS else PROTOCOL_VERSION


def model_config_schema_for_variant(variant: str) -> str:
    return (
        V4_MODEL_CONFIG_SCHEMA_VERSION
        if variant in SPATIAL_V4_VARIANTS
        else MODEL_CONFIG_SCHEMA_VERSION
    )


def assert_prefix_invariance(
    model,
    loader,
    mutation_tolerance: float = 1e-6,
    shape_tolerance: float = 1e-3,
) -> Dict[str, object]:
    """Hard gate: later inputs and padding must not affect a prefix state."""

    selected = None
    for batch in loader:
        for row, target_length in enumerate(batch.target_lengths):
            if int(target_length) > 1:
                selected = (batch, row, int(target_length))
                break
        if selected is not None:
            break
    if selected is None:
        raise RuntimeError("No multi-target validation sample is available for causal testing")

    batch, row, target_length = selected
    length = int(batch.X_lengths[row])
    cut = length - target_length
    locations = batch.X_all_loc[row:row + 1, :length].clone()
    times = batch.X_all_tim[row:row + 1, :length].clone()
    lengths = torch.tensor([length], dtype=torch.long, device=locations.device)

    mutated_locations = locations.clone()
    mutated_times = times.clone()
    mutated_locations[:, cut + 1:] = (mutated_locations[:, cut + 1:] + 1) % model.loc_size
    mutated_times[:, cut + 1:] = (mutated_times[:, cut + 1:] + 17) % 48

    model.eval()
    with torch.no_grad():
        full = model.encode_sequence(locations, times, lengths)
        mutated = model.encode_sequence(mutated_locations, mutated_times, lengths)
        truncated = model.encode_sequence(
            locations[:, :cut + 1],
            times[:, :cut + 1],
            torch.tensor([cut + 1], dtype=torch.long, device=locations.device),
        )

        padded_locations = torch.cat(
            [locations[:, :cut + 1], torch.full((1, 2), model.loc_size - 1, device=locations.device, dtype=torch.long)],
            dim=1,
        )
        padded_times = torch.cat(
            [times[:, :cut + 1], torch.full((1, 2), 47, device=times.device, dtype=torch.long)],
            dim=1,
        )
        padded = model.encode_sequence(
            padded_locations,
            padded_times,
            torch.tensor([cut + 1], dtype=torch.long, device=locations.device),
        )

    future_mutation_diff = float((full[:, cut] - mutated[:, cut]).abs().max().item())
    truncated_prefix_diff = float((full[:, cut] - truncated[:, -1]).abs().max().item())
    padding_diff = float((truncated - padded[:, :cut + 1]).abs().max().item())
    result = {
        "passed": (
            future_mutation_diff <= float(mutation_tolerance)
            and truncated_prefix_diff <= float(shape_tolerance)
            and padding_diff <= float(shape_tolerance)
        ),
        "future_mutation_tolerance": float(mutation_tolerance),
        "shape_change_tolerance": float(shape_tolerance),
        "sequence_length": length,
        "target_length": target_length,
        "tested_absolute_position": cut,
        "future_mutation_max_abs_diff": future_mutation_diff,
        "full_vs_truncated_max_abs_diff": truncated_prefix_diff,
        "padding_mutation_max_abs_diff": padding_diff,
    }
    if not result["passed"]:
        raise RuntimeError(f"Prefix-invariance hard gate failed: {result}")
    return result


def train_one_epoch(model, loader, optimizer, max_batches: Optional[int]) -> float:
    model.train()
    total_loss = 0.0
    total_queries = 0
    for batch_index, batch in enumerate(loader):
        if max_batches is not None and batch_index >= max_batches:
            break
        optimizer.zero_grad(set_to_none=True)
        outputs = model(batch, mode="train")
        loss = outputs["loss"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()
        queries = int(batch.Y_location.numel())
        total_loss += float(loss.item()) * queries
        total_queries += queries
    if total_queries == 0:
        raise RuntimeError("No training queries were processed")
    return total_loss / total_queries


def build_query_identity(
    dataset: str,
    test_file_sha256: str,
    series_id: Sequence[int],
    target_offset: Sequence[int],
    absolute_target_position: Sequence[int],
    labels: Sequence[int],
) -> Tuple[np.ndarray, str]:
    """Build stable per-query IDs and one canonical identity digest.

    The digest deliberately includes the label as well as the coordinates.  A
    split regenerated with different targets therefore cannot be paired with
    predictions from the old file even if its series layout happens to match.
    """

    normalized_hash = str(test_file_sha256).lower()
    if len(normalized_hash) != 64:
        raise ValueError("test_file_sha256 must be a 64-character SHA256 hex digest")
    try:
        bytes.fromhex(normalized_hash)
    except ValueError as error:
        raise ValueError("test_file_sha256 must contain hexadecimal characters") from error

    arrays = [
        np.asarray(values, dtype=np.int64).reshape(-1)
        for values in (series_id, target_offset, absolute_target_position, labels)
    ]
    lengths = {int(array.size) for array in arrays}
    if len(lengths) != 1:
        raise ValueError("Query identity fields must have the same length")
    series_array, offset_array, target_position_array, label_array = arrays
    if np.any(series_array < 0) or np.any(offset_array < 0) or np.any(target_position_array < 1):
        raise ValueError("Query identity coordinates are outside their valid zero-based ranges")

    query_ids = np.asarray(
        [
            f"causal-q1|{dataset}|test|{normalized_hash}|{int(series)}|{int(target)}"
            for series, target in zip(series_array, target_position_array)
        ],
        dtype=str,
    )
    if int(np.unique(query_ids).size) != int(query_ids.size):
        raise ValueError("Query IDs are not unique")

    canonical_rows = np.empty((series_array.size, 3), dtype="<i8")
    canonical_rows[:, 0] = series_array
    canonical_rows[:, 1] = target_position_array
    canonical_rows[:, 2] = label_array
    digest = hashlib.sha256()
    digest.update(normalized_hash.encode("ascii"))
    digest.update(canonical_rows.tobytes(order="C"))
    return query_ids, digest.hexdigest()


def evaluate(
    model,
    loader,
    max_batches: Optional[int],
    collect_predictions: bool = False,
    test_file_sha256: Optional[str] = None,
    dataset: Optional[str] = None,
):
    model.eval()
    total = 0
    exact_rr_sum = 0.0
    truncated_rr_sum = 0.0
    hit_sums = {1: 0.0, 5: 0.0, 10: 0.0, 20: 0.0}
    ndcg_sums = {5: 0.0, 10: 0.0, 20: 0.0}
    saved = {
        "labels": [],
        "ranks": [],
        "users": [],
        "target_positions": [],
        "series_id": [],
        "target_offset": [],
        "absolute_input_position": [],
        "absolute_target_position": [],
        "top20": [],
    }

    with torch.no_grad():
        for batch_index, batch in enumerate(loader):
            if max_batches is not None and batch_index >= max_batches:
                break
            logits = model(batch, mode="eval")["logits"]
            labels = batch.Y_location.long()
            query_count = int(labels.numel())
            k_max = min(20, int(logits.size(1)))
            top_indices = torch.topk(logits, k=k_max, dim=1).indices
            matches = top_indices.eq(labels.unsqueeze(1))

            target_score = logits.gather(1, labels.unsqueeze(1))
            exact_rank = 1 + logits.gt(target_score).sum(dim=1)
            exact_rr_sum += float((1.0 / exact_rank.to(torch.float64)).sum().item())

            found = matches.any(dim=1)
            top_rank = matches.to(torch.int64).argmax(dim=1) + 1
            truncated_rr = torch.where(
                found,
                1.0 / top_rank.to(torch.float64),
                torch.zeros_like(top_rank, dtype=torch.float64),
            )
            truncated_rr_sum += float(truncated_rr.sum().item())

            for k in hit_sums:
                usable = min(k, k_max)
                hit_sums[k] += float(matches[:, :usable].any(dim=1).sum().item())
            for k in ndcg_sums:
                usable = min(k, k_max)
                in_k = matches[:, :usable].any(dim=1)
                discounted = torch.where(
                    in_k,
                    1.0 / torch.log2(top_rank.to(torch.float64) + 1.0),
                    torch.zeros_like(top_rank, dtype=torch.float64),
                )
                ndcg_sums[k] += float(discounted.sum().item())

            if collect_predictions:
                if test_file_sha256 is None:
                    raise ValueError("test_file_sha256 is required when collecting predictions")
                if dataset is None:
                    raise ValueError("dataset is required when collecting predictions")
                if not hasattr(batch, "series_ids"):
                    raise ValueError("Prediction collection requires stable batch.series_ids")
                series_ids = torch.as_tensor(batch.series_ids, dtype=torch.long).cpu()
                sequence_lengths = torch.as_tensor(batch.X_lengths, dtype=torch.long).cpu()
                target_lengths = torch.as_tensor(batch.target_lengths, dtype=torch.long).cpu()
                if not (
                    series_ids.numel() == sequence_lengths.numel() == target_lengths.numel()
                ):
                    raise ValueError("Series IDs, sequence lengths, and target lengths do not align")
                if torch.any(target_lengths <= 0) or torch.any(target_lengths > sequence_lengths):
                    raise ValueError("Invalid target length while constructing query identity")

                user_ids = torch.repeat_interleave(
                    batch.X_users.detach().cpu(),
                    target_lengths,
                )
                offsets = torch.cat(
                    [torch.arange(int(length), dtype=torch.long) for length in target_lengths]
                )
                input_starts = sequence_lengths - target_lengths
                absolute_inputs = torch.repeat_interleave(input_starts, target_lengths) + offsets
                absolute_targets = absolute_inputs + 1
                flattened_series_ids = torch.repeat_interleave(series_ids, target_lengths)
                saved["labels"].append(labels.detach().cpu())
                saved["ranks"].append(exact_rank.detach().cpu())
                saved["users"].append(user_ids)
                # target_positions is retained as a backwards-compatible alias
                # for the now-explicit target_offset field.
                saved["target_positions"].append(offsets)
                saved["series_id"].append(flattened_series_ids)
                saved["target_offset"].append(offsets)
                saved["absolute_input_position"].append(absolute_inputs)
                saved["absolute_target_position"].append(absolute_targets)
                saved["top20"].append(top_indices.detach().cpu())

            total += query_count

    if total == 0:
        raise RuntimeError("No evaluation queries were processed")

    metrics = {
        "num_queries": int(total),
        "acc@1": hit_sums[1] / total,
        "hr@5": hit_sums[5] / total,
        "hr@10": hit_sums[10] / total,
        "hr@20": hit_sums[20] / total,
        "ndcg@5": ndcg_sums[5] / total,
        "ndcg@10": ndcg_sums[10] / total,
        "ndcg@20": ndcg_sums[20] / total,
        "mrr": exact_rr_sum / total,
        "mrr@20": truncated_rr_sum / total,
    }
    if collect_predictions:
        saved = {key: torch.cat(values, dim=0).numpy() for key, values in saved.items()}
        query_ids, identity_digest = build_query_identity(
            dataset=dataset,
            test_file_sha256=test_file_sha256,
            series_id=saved["series_id"],
            target_offset=saved["target_offset"],
            absolute_target_position=saved["absolute_target_position"],
            labels=saved["labels"],
        )
        # query_ids is the canonical analyzer-facing field.  query_id is kept
        # as a singular-name compatibility alias for early protocol drafts.
        saved["query_ids"] = query_ids
        saved["query_id"] = query_ids
        saved["query_identity_sha256"] = np.asarray(identity_digest)
    else:
        saved = None
    return metrics, saved


def write_json(path: Path, payload) -> None:
    temporary_path = path.with_name(f".{path.name}.tmp")
    with temporary_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary_path, path)


def setup_logging(run_dir: Path) -> Path:
    log_path = run_dir / f"train_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[logging.FileHandler(log_path), logging.StreamHandler()],
        force=True,
    )
    return log_path


def prepare_run_directory(run_dir: Path, overwrite: bool) -> None:
    """Reject completed runs, including training-only deferred runs."""

    completion_paths = [run_dir / "test_metrics.json", run_dir / "training_complete.json"]
    existing = [path for path in completion_paths if path.exists()]
    if existing and not overwrite:
        joined = ", ".join(str(path) for path in existing)
        raise FileExistsError(
            f"Completed output already exists: {joined}. "
            "Use the evaluate-only entry point for a deferred run, a new --run_name, "
            "or explicit --overwrite to retrain."
        )
    if overwrite:
        # Exact run artifacts only; historical logs remain available for audit.
        for name in (
            "test_metrics.json",
            "test_predictions.npz",
            "training_complete.json",
            "validation_metrics.json",
            "best_model.pt",
        ):
            path = run_dir / name
            if path.exists():
                path.unlink()


def parse_args():
    parser = argparse.ArgumentParser(description="Strictly causal next-POI core experiments")
    parser.add_argument("--dataset", required=True, choices=sorted(CONFIG_PATHS))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--backbone", required=True, choices=["gru", "transformer", "pythia"])
    parser.add_argument(
        "--variant",
        required=True,
        choices=[
            "id",
            "cat_add",
            "cat_gate",
            "cat_gate_shuffled",
            "geo_off_matched",
            "geo_single_p6",
            "geo_multi_mean",
            "geo_multi_attn",
            "geo_multi_attn_shuffled",
            "geo_v4_off_matched",
            "geo_v4_single_p6",
            "geo_v4_multi_mean",
            "geo_v4_multi_mean_shuffled",
        ],
    )
    parser.add_argument("--model_path", default=str(ROOT / "params" / "pythia-70M"))
    parser.add_argument("--category_source", choices=["auto", "real", "geogrid"], default="auto")
    parser.add_argument("--category_shuffle_seed", type=int, default=73129)
    parser.add_argument("--spatial_shuffle_seed", type=int, default=73129)
    parser.add_argument("--pseudo_bins_lat", type=int, default=8)
    parser.add_argument("--pseudo_bins_lng", type=int, default=8)
    parser.add_argument("--use_time", action="store_true", help="Add the same causal 48-bin time input to every variant")
    parser.add_argument("--use_user", action="store_true", help="Add the same user-ID prediction-head input to every variant")
    parser.add_argument("--hidden_size", type=int, default=512, help="GRU hidden width; Pythia width comes from its config")
    parser.add_argument("--user_dim", type=int, default=64)
    parser.add_argument("--category_dim", type=int, default=64)
    parser.add_argument("--spatial_dim", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument(
        "--selection_metric",
        choices=["mrr", "mrr@20", "hr@20", "acc@1"],
        default="mrr",
    )
    parser.add_argument("--seed", type=int, default=202408)
    parser.add_argument("--output_dir", default=str(ROOT / "SeRMS_fixed" / "causal_runs"))
    parser.add_argument("--run_name", default=None)
    parser.add_argument("--max_train_batches", type=int, default=None, help="Diagnostic smoke runs only")
    parser.add_argument("--max_eval_batches", type=int, default=None, help="Diagnostic smoke runs only")
    parser.add_argument("--audit_only", action="store_true", help="Load data/model, run the causal hard gate, then exit")
    parser.add_argument(
        "--defer_test",
        action="store_true",
        help=(
            "Train and select on validation, write the best checkpoint and "
            "training_complete.json, but do not load test trajectories or evaluate test"
        ),
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    protocol_version = protocol_version_for_variant(args.variant)

    run_name = args.run_name or f"{args.backbone}_{args.variant}"
    run_dir = Path(args.output_dir) / args.dataset / run_name / f"seed_{args.seed}"
    completed_path = run_dir / "test_metrics.json"
    training_complete_path = run_dir / "training_complete.json"
    prepare_run_directory(run_dir, overwrite=args.overwrite)
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = setup_logging(run_dir)
    diagnostic_only = args.audit_only or args.max_train_batches is not None or args.max_eval_batches is not None

    logging.info("Protocol: %s (strict prefix-only)", protocol_version)
    logging.info("Run: dataset=%s backbone=%s variant=%s seed=%d", args.dataset, args.backbone, args.variant, args.seed)
    if diagnostic_only:
        logging.warning("DIAGNOSTIC ONLY: batch limits are active; these metrics must not be reported in the paper")

    (
        (train_loader, val_loader, test_loader),
        category_lookup,
        spatial_bundle,
        metadata,
    ) = load_experiment_data(args, include_test=not args.defer_test)
    spatial_lookup = None if spatial_bundle is None else spatial_bundle["lookup"]
    spatial_vocab_sizes = (
        None
        if spatial_bundle is None
        else tuple(len(vocabulary) for vocabulary in spatial_bundle["vocabularies"])
    )
    model = CausalNextPOIModel(
        loc_size=metadata["loc_size"],
        user_size=metadata["user_size"],
        category_lookup=category_lookup,
        num_categories=metadata["category_count"],
        backbone=args.backbone,
        model_path=args.model_path,
        hidden_size=args.hidden_size,
        user_dim=args.user_dim,
        category_dim=args.category_dim,
        category_fusion=variant_fusion(args.variant),
        spatial_lookup=spatial_lookup,
        spatial_vocab_sizes=spatial_vocab_sizes,
        spatial_dim=args.spatial_dim,
        spatial_fusion=variant_spatial_fusion(args.variant),
        spatial_parameterization=variant_spatial_parameterization(args.variant),
        use_time=args.use_time,
        use_user=args.use_user,
        time_vocab_size=48,
        dropout=args.dropout,
    )

    initialization_audit = (
        audit_initial_parameters(model, args.seed)
        if args.variant in SPATIAL_V4_VARIANTS
        else None
    )
    model = model.to(args.device)

    # Random GPT-NeoX initialization consumes RNG while loading pretrained
    # Pythia does not. Reset the stochastic-training stream after construction
    # without changing either model's already-created parameters. The shuffled
    # train-loader order is controlled by its own explicitly seeded generator.
    set_seed(args.seed)

    parameters = model.parameter_breakdown()
    effective_spatial_lookup_sha256 = (
        None
        if metadata["spatial_catalog"] is None
        else metadata["spatial_catalog"]["effective_lookup"]["lookup_sha256"]
    )
    resolved_model_config = {
        "schema_version": model_config_schema_for_variant(args.variant),
        "loc_size": int(metadata["loc_size"]),
        "user_size": int(metadata["user_size"]),
        "num_categories": int(metadata["category_count"]),
        "backbone": args.backbone,
        "model_path": (
            str(Path(args.model_path).expanduser().resolve())
            if args.backbone in {"transformer", "pythia"}
            else None
        ),
        "hidden_size": int(args.hidden_size),
        "effective_hidden_size": int(model.hidden_size),
        "user_dim": int(args.user_dim),
        "category_dim": int(args.category_dim),
        "category_fusion": variant_fusion(args.variant),
        "spatial_fusion": variant_spatial_fusion(args.variant),
        "spatial_parameterization": variant_spatial_parameterization(args.variant),
        "spatial_dim": int(args.spatial_dim),
        "spatial_precisions": (
            list(SPATIAL_PRECISIONS) if spatial_bundle is not None else []
        ),
        "spatial_vocab_sizes": (
            list(spatial_vocab_sizes) if spatial_vocab_sizes is not None else []
        ),
        "spatial_lookup_sha256": effective_spatial_lookup_sha256,
        "use_time": bool(args.use_time),
        "use_user": bool(args.use_user),
        "time_vocab_size": 48,
        "dropout": float(args.dropout),
    }
    category_lookup_array = category_lookup.cpu().numpy()
    np.save(run_dir / "category_lookup.npy", category_lookup_array)
    category_lookup_sha256 = hashlib.sha256(
        np.ascontiguousarray(category_lookup_array).tobytes()
    ).hexdigest()
    initialization_audit_manifest = None
    if initialization_audit is not None:
        initialization_audit_path = run_dir / "initialization_audit.json"
        write_json(initialization_audit_path, initialization_audit)
        initialization_audit_manifest = {
            "filename": initialization_audit_path.name,
            "file_sha256": sha256_file(initialization_audit_path),
            "schema_version": initialization_audit["schema_version"],
            "groups": initialization_audit["groups"],
        }
    if spatial_bundle is not None:
        np.save(run_dir / "spatial_lookup.npy", spatial_bundle["lookup"].cpu().numpy())
        np.save(
            run_dir / "spatial_lookup_unshuffled.npy",
            spatial_bundle["unshuffled_lookup"].cpu().numpy(),
        )
        write_json(
            run_dir / "spatial_vocabularies.json",
            {
                "precisions": list(SPATIAL_PRECISIONS),
                "id_to_prefix": [
                    list(vocabulary) for vocabulary in spatial_bundle["vocabularies"]
                ],
            },
        )
    manifest = {
        "protocol": protocol_version,
        "strict_prefix_only": True,
        "diagnostic_only": diagnostic_only,
        "test_evaluation_deferred": bool(args.defer_test),
        "command": sys.argv,
        "dataset": args.dataset,
        "backbone": args.backbone,
        "variant": args.variant,
        "category_fusion": variant_fusion(args.variant),
        "category_shuffle_seed": args.category_shuffle_seed if args.variant == "cat_gate_shuffled" else None,
        "category_lookup_sha256": category_lookup_sha256,
        "spatial_fusion": variant_spatial_fusion(args.variant),
        "spatial_parameterization": variant_spatial_parameterization(args.variant),
        "spatial_shuffle_seed": (
            int(args.spatial_shuffle_seed)
            if args.variant
            in {"geo_multi_attn_shuffled", "geo_v4_multi_mean_shuffled"}
            else None
        ),
        "spatial_lookup_sha256": effective_spatial_lookup_sha256,
        "use_time": bool(args.use_time),
        "uses_user_id_in_prediction_head": bool(args.use_user),
        "seed": int(args.seed),
        "training_rng_reseed_after_model_init": int(args.seed),
        "initial_parameter_sha256": (
            None
            if initialization_audit is None
            else initialization_audit["groups"]["all"]["sha256"]
        ),
        "initialization_audit": initialization_audit_manifest,
        "selection_metric": args.selection_metric,
        "optimizer": {
            "name": "AdamW",
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "batch_size": args.batch_size,
            "epochs": args.epochs,
            "patience": args.patience,
        },
        "parameters": parameters,
        "software": {
            "python": sys.version,
            "torch": torch.__version__,
            "transformers": transformers.__version__,
        },
        "source_sha256": {
            "model/causal_core.py": sha256_file(ROOT / "SeRMS_fixed" / "model" / "causal_core.py"),
            "train_causal_core.py": sha256_file(Path(__file__).resolve()),
        },
        "resolved_model_config": resolved_model_config,
        "diagnostic_limits": {
            "max_train_batches": args.max_train_batches,
            "max_eval_batches": args.max_eval_batches,
        },
        "query_identity_schema": QUERY_IDENTITY_SCHEMA,
        "query_identity_sha256": None,
        **metadata,
    }
    write_json(run_dir / "run_manifest.json", manifest)
    logging.info("Category source=%s count=%d", metadata["category_source"], metadata["category_count"])
    if metadata["spatial_catalog"] is not None:
        logging.info(
            "Spatial source=static catalog precisions=%s vocab_sizes=%s lookup_sha256=%s",
            SPATIAL_PRECISIONS,
            spatial_vocab_sizes,
            effective_spatial_lookup_sha256,
        )
    logging.info("Parameters=%s", parameters)

    causal_audit = assert_prefix_invariance(model, val_loader)
    write_json(run_dir / "causal_invariance.json", causal_audit)
    logging.info("Prefix-invariance hard gate passed: %s", causal_audit)
    if args.audit_only:
        logging.info("Audit-only run completed; no training or paper metrics were produced")
        return

    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=5, min_lr=1e-6)
    best_score = float("-inf")
    best_epoch = -1
    best_validation_metrics = None
    stale_epochs = 0
    checkpoint_path = run_dir / "best_model.pt"

    for epoch in range(args.epochs):
        start = time.time()
        train_loss = train_one_epoch(model, train_loader, optimizer, args.max_train_batches)
        val_metrics, _ = evaluate(model, val_loader, args.max_eval_batches)
        score = float(val_metrics[args.selection_metric])
        scheduler.step(score)
        logging.info(
            "epoch=%d loss=%.6f val_mrr=%.6f val_mrr@20=%.6f val_acc@1=%.6f "
            "val_hr@20=%.6f selected(%s)=%.6f lr=%.3g seconds=%.1f",
            epoch,
            train_loss,
            val_metrics["mrr"],
            val_metrics["mrr@20"],
            val_metrics["acc@1"],
            val_metrics["hr@20"],
            args.selection_metric,
            score,
            optimizer.param_groups[0]["lr"],
            time.time() - start,
        )

        if score > best_score:
            best_score = score
            best_epoch = epoch
            best_validation_metrics = dict(val_metrics)
            stale_epochs = 0
            torch.save(
                {
                    "epoch": epoch,
                    "state_dict": model.state_dict(),
                    "validation_metrics": val_metrics,
                    "manifest": manifest,
                },
                checkpoint_path,
            )
        else:
            stale_epochs += 1
            if stale_epochs >= args.patience:
                logging.info("Early stopping after %d stale epochs", stale_epochs)
                break

    if best_validation_metrics is None or best_epoch < 0 or not checkpoint_path.exists():
        raise RuntimeError("Training finished without producing a best checkpoint")
    write_json(run_dir / "validation_metrics.json", best_validation_metrics)
    checkpoint_sha256 = sha256_file(checkpoint_path)
    manifest["selected_checkpoint"] = {
        "filename": checkpoint_path.name,
        "sha256": checkpoint_sha256,
    }
    write_json(run_dir / "run_manifest.json", manifest)
    training_complete = {
        "protocol": manifest["protocol"],
        "training_complete": True,
        "diagnostic_only": diagnostic_only,
        "dataset": args.dataset,
        "backbone": args.backbone,
        "variant": args.variant,
        "seed": int(args.seed),
        "best_epoch": int(best_epoch),
        "best_validation_score": float(best_score),
        "validation_metrics": best_validation_metrics,
        "selection_metric": args.selection_metric,
        "checkpoint": checkpoint_path.name,
        "checkpoint_sha256": checkpoint_sha256,
        "test_evaluation": "deferred" if args.defer_test else "pending",
        "completed_at": datetime.now().astimezone().isoformat(),
    }
    write_json(training_complete_path, training_complete)
    if args.defer_test:
        logging.info(
            "Training complete; test evaluation was deferred. Artifacts: %s (log: %s)",
            run_dir,
            log_path,
        )
        return

    if test_loader is None:
        raise RuntimeError("Test loader is unavailable for a non-deferred run")
    checkpoint = torch.load(checkpoint_path, map_location=args.device)
    model.load_state_dict(checkpoint["state_dict"])
    test_metrics, predictions = evaluate(
        model,
        test_loader,
        args.max_eval_batches,
        collect_predictions=True,
        test_file_sha256=metadata["data_sha256"]["test"],
        dataset=args.dataset,
    )
    query_identity_sha256 = str(predictions["query_identity_sha256"].item())
    result = {
        "protocol": manifest["protocol"],
        "diagnostic_only": diagnostic_only,
        "dataset": args.dataset,
        "backbone": args.backbone,
        "variant": args.variant,
        "seed": int(args.seed),
        "best_epoch": int(best_epoch),
        "best_validation_score": float(best_score),
        "validation_metrics": best_validation_metrics,
        "selection_metric": args.selection_metric,
        "test_file_sha256": metadata["data_sha256"]["test"],
        "query_identity_schema": QUERY_IDENTITY_SCHEMA,
        "query_identity_sha256": query_identity_sha256,
        # Backwards-compatible name; it now uses the canonical identity digest.
        "query_manifest_sha256": query_identity_sha256,
        **test_metrics,
    }
    np.savez_compressed(run_dir / "test_predictions.npz", **predictions)
    write_json(completed_path, result)
    manifest["query_identity_sha256"] = query_identity_sha256
    manifest["test_evaluation_deferred"] = False
    write_json(run_dir / "run_manifest.json", manifest)
    training_complete["test_evaluation"] = "completed"
    training_complete["query_identity_sha256"] = query_identity_sha256
    training_complete["test_completed_at"] = datetime.now().astimezone().isoformat()
    write_json(training_complete_path, training_complete)
    logging.info("Test metrics: %s", result)
    logging.info("Artifacts: %s (log: %s)", run_dir, log_path)


if __name__ == "__main__":
    main()
