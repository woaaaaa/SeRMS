from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

# Loaded lazily after argument parsing so `--help` remains usable before the
# optional scientific-graph dependencies are installed.
pd = None
sp = None
BallTree = None

PROTOCOL = "source_pinned_hypergraph_common_interface_v1"
EARTH_RADIUS_KM = 6371.0
METHODS = {
    "DCHL": {
        "repo": "https://github.com/icmpnorequest/SIGIR2024_DCHL.git",
        "commit": "307cadf4fca7d49d71c14ebcb535da7953a51439",
        "hashes": {
            "model.py": "dc3a875b843e1cdff38e52c2ce0c149531202c198bf2ea1d63f024939dd6d2d8",
            "dataset.py": "e0dbf33a96580736c036ff8ce0657aba8be926763306b06023a2c6514008690d",
            "run.py": "45b4339fb71b9521a3fc6cc91833e4bd17e9889af1fa826173fe8e7a7c4dfcc7",
            "utils.py": "f54506b9d79c819ebebc1cb07ff65bb82f86c8583b74561569bf40fbc5048d9c",
            "metrics.py": "bcdc2e88d6ea348a510c5f709c2ac4f9117df7b5b9a670583f9de3f92de83049",
        },
    },
    "ASTHL": {
        "repo": "https://github.com/icmpnorequest/ICASSP2024_ASTHL.git",
        "commit": "dda938223d62e39d961ca9e74c73a59da80cbcb0",
        "hashes": {
            "model.py": "84ca2ec9828c0fba83a88025c2960d431820ff9234c7ee1a207d99206d8db003",
            "dataset.py": "4cf55533656573eee73610e29981d0d0e4406a31928620abcf8f4d3b88bb906c",
            "run.py": "98e4d7598ca754e486c7ff8866dfc015dc8e7121b31965257f6f08331771acb1",
            "utils.py": "8199e702251870d6ed8d6f3f8ecb90bd3134d866e4d2ea36913fa460d26d393f",
            "metrics.py": "14e6162bd9c7cd0260d97cf29e3ead78f6787eeb2a435d48de0d8bb25fa5956f",
        },
    },
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)


def split_path(data_root: Path, dataset: str, split: str) -> Path:
    base = data_root / "new_datasets"
    matches = sorted(base.glob(f"{split}_{dataset}_*.npz"))
    if len(matches) != 1:
        raise RuntimeError(f"expected exactly one {split} archive for {dataset}, got {matches}")
    return matches[0]


def verify_official_source(method: str, root: Path) -> Dict[str, str]:
    spec = METHODS[method]
    actual = {}
    for name, expected in spec["hashes"].items():
        path = root / name
        if not path.exists():
            raise FileNotFoundError(path)
        digest = sha256_file(path)
        if digest != expected:
            raise RuntimeError(f"{method} source hash mismatch for {name}: {digest} != {expected}")
        actual[name] = digest
    return actual


def load_official_model_module(method: str, root: Path):
    name = f"serms_{method.lower()}_official_model"
    spec = importlib.util.spec_from_file_location(name, root / "model.py")
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import {root / 'model.py'}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def to_torch_sparse(matrix: sp.spmatrix, device: torch.device) -> torch.Tensor:
    coo = matrix.tocoo()
    indices = torch.as_tensor(np.vstack([coo.row, coo.col]), dtype=torch.long)
    values = torch.as_tensor(coo.data, dtype=torch.float32)
    return torch.sparse_coo_tensor(indices, values, size=coo.shape, device=device).coalesce()


def row_normalize(matrix: sp.csr_matrix) -> sp.csr_matrix:
    rowsum = np.asarray(matrix.sum(axis=1)).reshape(-1)
    inv = np.zeros_like(rowsum, dtype=np.float64)
    nonzero = rowsum != 0
    inv[nonzero] = 1.0 / rowsum[nonzero]
    return sp.diags(inv).dot(matrix).tocsr()


def haversine_km(lon1: float, lat1: float, lon2: float, lat2: float) -> float:
    lon1, lat1, lon2, lat2 = map(math.radians, [lon1, lat1, lon2, lat2])
    dlon = lon2 - lon1
    dlat = lat2 - lat1
    value = math.sin(dlat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
    return 2 * EARTH_RADIUS_KM * math.asin(math.sqrt(value))


def build_geo_graph(lat: np.ndarray, lon: np.ndarray, threshold_km: float) -> sp.csr_matrix:
    num_pois = len(lat)
    valid = np.isfinite(lat) & np.isfinite(lon)
    valid_ids = np.where(valid)[0]
    if len(valid_ids) == 0:
        return sp.csr_matrix((num_pois, num_pois), dtype=np.float32)
    coords = np.deg2rad(np.column_stack([lat[valid], lon[valid]]))
    tree = BallTree(coords, metric="haversine")
    neighbors = tree.query_radius(coords, r=float(threshold_km) / EARTH_RADIUS_KM, return_distance=False)
    rows: List[np.ndarray] = []
    cols: List[np.ndarray] = []
    for local_index, local_neighbors in enumerate(neighbors):
        if len(local_neighbors) == 0:
            continue
        rows.append(np.full(len(local_neighbors), valid_ids[local_index], dtype=np.int64))
        cols.append(valid_ids[np.asarray(local_neighbors, dtype=np.int64)])
    if not rows:
        return sp.csr_matrix((num_pois, num_pois), dtype=np.float32)
    rr = np.concatenate(rows)
    cc = np.concatenate(cols)
    data = np.ones(len(rr), dtype=np.float32)
    adjacency = sp.csr_matrix((data, (rr, cc)), shape=(num_pois, num_pois))
    adjacency.data[:] = 1.0
    adjacency.eliminate_zeros()
    return row_normalize(adjacency)


def build_user_hypergraph(histories: Dict[int, List[int]], num_users: int, num_pois: int) -> Tuple[sp.csr_matrix, sp.csr_matrix]:
    rows: List[int] = []
    cols: List[int] = []
    for user, sequence in histories.items():
        for poi in set(map(int, sequence)):
            if 0 <= poi < num_pois:
                rows.append(poi)
                cols.append(user)
    h_pu = sp.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(num_pois, num_users))
    h_pu.data[:] = 1.0
    return row_normalize(h_pu), row_normalize(h_pu.T.tocsr())


def build_directed_hypergraph(histories: Dict[int, List[int]], num_pois: int) -> Tuple[sp.csr_matrix, sp.csr_matrix]:
    targets_by_source: Dict[int, set] = {}
    for sequence0 in histories.values():
        sequence = [int(value) for value in sequence0 if 0 <= int(value) < num_pois]
        later: set = set()
        for source in reversed(sequence):
            if later:
                targets_by_source.setdefault(source, set()).update(later)
            later.add(source)
    rows: List[int] = []
    cols: List[int] = []
    for source, targets in targets_by_source.items():
        rows.extend([source] * len(targets))
        cols.extend(sorted(targets))
    h_source = sp.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(num_pois, num_pois))
    h_source.data[:] = 1.0
    return row_normalize(h_source), row_normalize(h_source.T.tocsr())


def synthetic_graph_equivalence_audit() -> dict:
    histories = {0: [0, 1, 2, 1], 1: [2, 3, 4], 2: [4, 0]}
    num_users, num_pois = 3, 5
    hg_pu, hg_up = build_user_hypergraph(histories, num_users, num_pois)
    dense_h = np.zeros((num_pois, num_users), dtype=np.float64)
    for user, sequence in histories.items():
        for poi in sequence:
            dense_h[poi, user] = 1.0
    ref_pu = row_normalize(sp.csr_matrix(dense_h))
    ref_up = row_normalize(sp.csr_matrix(dense_h.T))
    hg_source, hg_target = build_directed_hypergraph(histories, num_pois)
    dense_source = np.zeros((num_pois, num_pois), dtype=np.float64)
    for sequence in histories.values():
        for i in range(len(sequence) - 1):
            for j in range(i + 1, len(sequence)):
                dense_source[sequence[i], sequence[j]] = 1.0
    ref_source = row_normalize(sp.csr_matrix(dense_source))
    ref_target = row_normalize(sp.csr_matrix(dense_source.T))
    lat = np.array([0.0, 0.0, 0.01, 0.1, np.nan], dtype=np.float64)
    lon = np.array([0.0, 0.01, 0.0, 0.1, 0.0], dtype=np.float64)
    threshold = 2.5
    geo = build_geo_graph(lat, lon, threshold)
    dense_geo = np.zeros((5, 5), dtype=np.float64)
    for i in range(5):
        for j in range(i, 5):
            if not (np.isfinite(lat[i]) and np.isfinite(lon[i]) and np.isfinite(lat[j]) and np.isfinite(lon[j])):
                continue
            if haversine_km(lon[i], lat[i], lon[j], lat[j]) <= threshold:
                dense_geo[i, j] = 1.0
                dense_geo[j, i] = 1.0
    ref_geo = row_normalize(sp.csr_matrix(dense_geo))

    def maxdiff(left: sp.csr_matrix, right: sp.csr_matrix) -> float:
        difference = (left - right).tocoo()
        return float(np.max(np.abs(difference.data))) if difference.nnz else 0.0

    result = {
        "user_hg_pu_max_abs_diff": maxdiff(hg_pu, ref_pu),
        "user_hg_up_max_abs_diff": maxdiff(hg_up, ref_up),
        "directed_hg_src_max_abs_diff": maxdiff(hg_source, ref_source),
        "directed_hg_tar_max_abs_diff": maxdiff(hg_target, ref_target),
        "geo_graph_max_abs_diff": maxdiff(geo, ref_geo),
    }
    tolerance = 1e-7
    result["tolerance"] = tolerance
    result["passed"] = all(value <= tolerance for key, value in result.items() if key.endswith("diff"))
    return result


def timestamp_value(value) -> int:
    try:
        return int(pd.Timestamp(value).value)
    except Exception:
        return 0


def load_train_histories(train_path: Path) -> Tuple[Dict[int, List[int]], Dict[int, int], dict]:
    with np.load(train_path, allow_pickle=True) as archive:
        users = archive["trainX_users"]
        x_locations = archive["trainX_locations"]
        y_locations = archive["trainY_locations"]
        x_times = archive["trainX_arrival_times"]
        latest_index: Dict[int, int] = {}
        latest_time: Dict[int, int] = {}
        monotonic = True
        seen_last: Dict[int, int] = {}
        for index, raw_user in enumerate(users):
            user = int(raw_user)
            times = list(x_times[index])
            timestamp = timestamp_value(times[-1]) if times else index
            if user in seen_last and timestamp < seen_last[user]:
                monotonic = False
            seen_last[user] = timestamp
            if user not in latest_time or timestamp >= latest_time[user]:
                latest_time[user] = timestamp
                latest_index[user] = index
        histories: Dict[int, List[int]] = {}
        labels: Dict[int, int] = {}
        for user, index in latest_index.items():
            sequence = [int(value) for value in list(x_locations[index])]
            targets = [int(value) for value in list(y_locations[index])]
            if not sequence or not targets:
                continue
            histories[user] = sequence
            labels[user] = targets[-1]
    lengths = np.asarray([len(value) for value in histories.values()], dtype=np.int64)
    audit = {
        "series_order_monotonic_within_user": bool(monotonic),
        "train_users": int(len(histories)),
        "history_min": int(lengths.min()) if len(lengths) else 0,
        "history_max": int(lengths.max()) if len(lengths) else 0,
        "history_mean": float(lengths.mean()) if len(lengths) else 0.0,
        "training_target_rule": "latest train series per real user; full observed X history -> final train Y next-POI label",
    }
    return histories, labels, audit


def load_queries(path: Path, split: str) -> dict:
    with np.load(path, allow_pickle=True) as archive:
        users = archive[f"{split}X_users"]
        y_locations = archive[f"{split}Y_locations"]
        target_lengths = archive[f"{split}X_target_lengths"]
        query_users: List[int] = []
        query_labels: List[int] = []
        series_ids: List[int] = []
        offsets: List[int] = []
        query_ids: List[str] = []
        for index, raw_user in enumerate(users):
            labels = [int(value) for value in list(y_locations[index])]
            target_length = int(target_lengths[index])
            if len(labels) != target_length:
                raise RuntimeError(f"{split} series {index}: len(Y)={len(labels)} != target_length={target_length}")
            user = int(raw_user)
            for offset, label in enumerate(labels):
                query_users.append(user)
                query_labels.append(label)
                series_ids.append(index)
                offsets.append(offset)
                query_ids.append(f"{split}|series={index}|offset={offset}|user={user}|label={label}")
    digest = hashlib.sha256("\n".join(query_ids).encode("utf-8")).hexdigest()
    return {
        "users": np.asarray(query_users, dtype=np.int64),
        "labels": np.asarray(query_labels, dtype=np.int64),
        "series_id": np.asarray(series_ids, dtype=np.int64),
        "target_offset": np.asarray(offsets, dtype=np.int64),
        "query_ids": np.asarray(query_ids),
        "query_identity_sha256": digest,
    }


def load_static_catalog(test_path: Path) -> Tuple[np.ndarray, np.ndarray]:
    with np.load(test_path, allow_pickle=True) as archive:
        if "feature_lat_ori" not in archive.files or "feature_lng_ori" not in archive.files:
            raise RuntimeError(f"{test_path.name} lacks full-catalog static coordinates")
        lat = np.asarray(archive["feature_lat_ori"], dtype=np.float64)
        lon = np.asarray(archive["feature_lng_ori"], dtype=np.float64)
    if len(lat) != len(lon):
        raise RuntimeError("lat/lon catalog length mismatch")
    return lat, lon


@dataclass
class GraphAssets:
    poi_geo_graph: torch.Tensor
    HG_pu: torch.Tensor
    HG_up: torch.Tensor
    HG_poi_src: torch.Tensor
    HG_poi_tar: torch.Tensor
    pad_all_train_sessions: torch.Tensor


def build_assets(histories: Dict[int, List[int]], num_users: int, lat: np.ndarray, lon: np.ndarray, threshold_km: float, device: torch.device) -> Tuple[GraphAssets, dict]:
    num_pois = len(lat)
    geo = build_geo_graph(lat, lon, threshold_km)
    hg_pu, hg_up = build_user_hypergraph(histories, num_users, num_pois)
    hg_source, hg_target = build_directed_hypergraph(histories, num_pois)
    stats = {
        "num_users": int(num_users),
        "num_pois": int(num_pois),
        "geo_nnz": int(geo.nnz),
        "user_hg_nnz": int(hg_pu.nnz),
        "directed_hg_nnz": int(hg_source.nnz),
        "static_coordinate_finite_fraction": float(np.mean(np.isfinite(lat) & np.isfinite(lon))),
    }
    assets = GraphAssets(
        poi_geo_graph=to_torch_sparse(geo, device),
        HG_pu=to_torch_sparse(hg_pu, device),
        HG_up=to_torch_sparse(hg_up, device),
        HG_poi_src=to_torch_sparse(hg_source, device),
        HG_poi_tar=to_torch_sparse(hg_target, device),
        pad_all_train_sessions=torch.empty((0,), dtype=torch.long, device=device),
    )
    return assets, stats


def released_args(distance_threshold: float) -> SimpleNamespace:
    return SimpleNamespace(
        distance_threshold=float(distance_threshold),
        batch_size=200,
        emb_dim=128,
        lr=1e-3,
        decay=5e-4,
        dropout=0.3,
        lambda_cl=0.1,
        num_mv_layers=3,
        num_geo_layers=3,
        num_di_layers=3,
        temperature=0.1,
        keep_rate=1.0,
        keep_rate_poi=1.0,
        lr_scheduler_factor=0.1,
    )


def instantiate_model(method: str, module, num_users: int, num_pois: int, args_namespace, device: torch.device):
    cls = getattr(module, method)
    return cls(num_users, num_pois, args_namespace, device).to(device)


def model_scores(method: str, model, assets: GraphAssets, user_ids: np.ndarray, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    batch = {"user_idx": torch.as_tensor(user_ids, dtype=torch.long, device=device)}
    if method == "DCHL":
        predictions, loss_cl_users, loss_cl_pois = model(assets, batch)
        return predictions, loss_cl_users + loss_cl_pois
    batch_users_embeddings, pois_embeddings, loss_cl_pois = model(assets, batch)
    return torch.matmul(batch_users_embeddings, pois_embeddings.t()), loss_cl_pois


def scorer_input_audit(method: str, model, assets: GraphAssets, user: int, device: torch.device) -> dict:
    model.eval()
    with torch.no_grad():
        first, _ = model_scores(method, model, assets, np.asarray([user], dtype=np.int64), device)
        second, _ = model_scores(method, model, assets, np.asarray([user], dtype=np.int64), device)
    difference = float((first - second).abs().max().item())
    return {
        "labels_are_external_supervision_only": True,
        "repeated_eval_max_abs_diff": difference,
        "query_prefix_consumed_by_released_model": False,
        "train_only_user_graph": True,
    }


def evaluate_queries(method: str, model, assets: GraphAssets, queries: dict, device: torch.device, batch_users: int, save_predictions: bool = False) -> Tuple[dict, dict | None]:
    model.eval()
    query_users = queries["users"]
    query_labels = queries["labels"]
    unique_users = np.unique(query_users)
    user_to_queries: Dict[int, np.ndarray] = {int(user): np.where(query_users == user)[0] for user in unique_users}
    total = len(query_users)
    ranks = np.empty(total, dtype=np.int64)
    top20 = np.empty((total, 20), dtype=np.int64) if save_predictions else None
    cross_entropy_sum = 0.0
    with torch.no_grad():
        for start in range(0, len(unique_users), batch_users):
            users_batch = unique_users[start:start + batch_users].astype(np.int64)
            logits, _ = model_scores(method, model, assets, users_batch, device)
            for row, raw_user in enumerate(users_batch):
                user = int(raw_user)
                query_indices = user_to_queries[user]
                labels = torch.as_tensor(query_labels[query_indices], dtype=torch.long, device=device)
                row_logits = logits[row]
                target_scores = row_logits[labels]
                row_ranks = 1 + (row_logits.unsqueeze(0) > target_scores.unsqueeze(1)).sum(dim=1)
                ranks[query_indices] = row_ranks.cpu().numpy().astype(np.int64)
                cross_entropy_sum += float(F.cross_entropy(row_logits.unsqueeze(0).expand(len(labels), -1), labels, reduction="sum").item())
                if top20 is not None:
                    k = min(20, row_logits.numel())
                    top = torch.topk(row_logits, k=k).indices.cpu().numpy().astype(np.int64)
                    if k < 20:
                        padded = np.full(20, -1, dtype=np.int64)
                        padded[:k] = top
                        top = padded
                    top20[query_indices] = top[None, :]
    reciprocal_rank = 1.0 / ranks.astype(np.float64)
    metrics = {
        "mrr": float(reciprocal_rank.mean()),
        "acc@1": float(np.mean(ranks <= 1)),
        "hr@5": float(np.mean(ranks <= 5)),
        "hr@10": float(np.mean(ranks <= 10)),
        "hr@20": float(np.mean(ranks <= 20)),
        "ndcg@5": float(np.mean(np.where(ranks <= 5, 1.0 / np.log2(ranks + 1.0), 0.0))),
        "ndcg@10": float(np.mean(np.where(ranks <= 10, 1.0 / np.log2(ranks + 1.0), 0.0))),
        "ndcg@20": float(np.mean(np.where(ranks <= 20, 1.0 / np.log2(ranks + 1.0), 0.0))),
        "num_queries": int(total),
        "cross_entropy": float(cross_entropy_sum / max(total, 1)),
    }
    predictions = {"ranks": ranks, "top20": top20} if save_predictions else None
    return metrics, predictions


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", required=True, choices=sorted(METHODS))
    parser.add_argument("--dataset", required=True, choices=["www_BKC", "www_TKY", "www_WEE", "www_GOW"])
    parser.add_argument("--seed", type=int, default=202761)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--data_root", required=True)
    parser.add_argument("--official_root", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--stage", choices=["audit", "train", "eval"], default="train")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=200)
    parser.add_argument("--eval_user_batch", type=int, default=64)
    parser.add_argument("--distance_threshold", type=float, default=2.5)
    return parser.parse_args()


def main():
    args = parse_args()
    global pd, sp, BallTree
    import pandas as _pd
    import scipy.sparse as _sp
    from sklearn.neighbors import BallTree as _BallTree
    pd, sp, BallTree = _pd, _sp, _BallTree
    method = args.method
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device(args.device)
    data_root = Path(args.data_root)
    official_root = Path(args.official_root)
    output_root = Path(args.output_dir)
    train_path = split_path(data_root, args.dataset, "train")
    val_path = split_path(data_root, args.dataset, "val")
    test_path = split_path(data_root, args.dataset, "test")
    source_hashes = verify_official_source(method, official_root)
    module = load_official_model_module(method, official_root)
    histories, train_labels, train_audit = load_train_histories(train_path)
    val_queries = load_queries(val_path, "val")
    lat, lon = load_static_catalog(test_path)
    num_pois = len(lat)
    num_users = max(histories.keys()) + 1
    if len(val_queries["users"]) and int(val_queries["users"].max()) >= num_users:
        raise RuntimeError("validation contains user id absent from train user embedding range")
    graph_audit = synthetic_graph_equivalence_audit()
    if not graph_audit["passed"]:
        raise RuntimeError(graph_audit)
    assets, graph_stats = build_assets(histories, num_users, lat, lon, args.distance_threshold, device)
    released = released_args(args.distance_threshold)
    model = instantiate_model(method, module, num_users, num_pois, released, device)
    active_users = np.asarray(sorted(set(train_labels).intersection(histories)), dtype=np.int64)
    active_labels = np.asarray([train_labels[int(user)] for user in active_users], dtype=np.int64)
    audit_user = int(active_users[0])
    input_audit = scorer_input_audit(method, model, assets, audit_user, device)
    run_dir = output_root / method / args.dataset / f"seed_{args.seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "protocol": PROTOCOL,
        "method": method,
        "dataset": args.dataset,
        "seed": int(args.seed),
        "official_source": {
            "repository": METHODS[method]["repo"],
            "commit": METHODS[method]["commit"],
            "root": str(official_root),
            "sha256": source_hashes,
        },
        "source_sha256": sha256_file(Path(__file__).resolve()),
        "released_configuration": vars(released),
        "common_interface": {
            "epochs": int(args.epochs),
            "batch_size": int(args.batch_size),
            "selection_split": "common chronological validation",
            "selection_metric": "exact full-catalog MRR",
            "held_out_test_evaluation": "deferred to separate eval stage",
        },
        "adaptations": [
            "official model.py is imported byte-identically from the pinned source",
            "released real-user hypergraph semantics are retained; common prefixes are not converted into pseudo-users",
            "train graph and one released-style next-POI supervision target per real user are derived only from the train archive",
            "validation/test common queries reuse the released user-level scorer; the released model does not consume the current-session prefix at inference",
            "dense graph constructors are replaced by mathematically equivalent sparse/BallTree execution; synthetic equality audit must pass",
            "checkpoint selection uses common validation exact full-catalog MRR",
            "test trajectories/labels are unavailable during training; only full-catalog static latitude/longitude are read from the test container because preprocessing stores them there",
        ],
        "classification_note": "source-pinned task adaptation; architecture/objective retained, released scorer is user-level rather than observed-prefix-conditioned",
        "train_audit": train_audit,
        "graph_equivalence_audit": graph_audit,
        "graph_stats": graph_stats,
        "scorer_input_audit": input_audit,
        "train_users": int(len(active_users)),
        "validation_queries": int(len(val_queries["labels"])),
        "validation_query_identity_sha256": val_queries["query_identity_sha256"],
        "train_sha256": sha256_file(train_path),
        "validation_sha256": sha256_file(val_path),
        "test_sha256": sha256_file(test_path),
        "test_trajectories_loaded": False,
        "test_targets_loaded": False,
        "static_catalog_attributes_accessed_from_test_container": True,
    }
    write_json(run_dir / "run_manifest.json", manifest)
    write_json(run_dir / "graph_equivalence_audit.json", graph_audit)
    write_json(run_dir / "scorer_input_audit.json", input_audit)
    if args.stage == "audit":
        model.eval()
        with torch.no_grad():
            scores, contrastive_loss = model_scores(method, model, assets, active_users[: min(len(active_users), 2)], device)
        print(json.dumps({
            "stage": "audit",
            "scores_shape": list(scores.shape),
            "contrastive_loss_finite": bool(torch.isfinite(contrastive_loss).item()),
            "manifest": manifest,
        }, indent=2, sort_keys=True))
        return

    checkpoint_path = run_dir / "best_model.pt"
    complete_path = run_dir / "training_complete.json"
    if args.stage == "train":
        if complete_path.exists():
            raise FileExistsError(complete_path)
        optimizer = torch.optim.Adam(model.parameters(), lr=released.lr, weight_decay=released.decay)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=released.lr_scheduler_factor)
        best = -math.inf
        best_epoch = -1
        best_metrics = None
        history = []
        random_generator = np.random.default_rng(args.seed)
        monitor_loss = math.inf
        for epoch in range(args.epochs):
            model.train()
            order = random_generator.permutation(len(active_users))
            losses: List[float] = []
            for start in range(0, len(order), args.batch_size):
                indices = order[start:start + args.batch_size]
                users_batch = active_users[indices]
                labels_batch = torch.as_tensor(active_labels[indices], dtype=torch.long, device=device)
                optimizer.zero_grad(set_to_none=True)
                predictions, contrastive_loss = model_scores(method, model, assets, users_batch, device)
                recommendation_loss = F.cross_entropy(predictions, labels_batch)
                loss = recommendation_loss + released.lambda_cl * contrastive_loss
                loss.backward()
                optimizer.step()
                losses.append(float(loss.item()))
            validation_metrics, _ = evaluate_queries(method, model, assets, val_queries, device, args.eval_user_batch, False)
            monitor_loss = min(monitor_loss, float(validation_metrics["cross_entropy"]))
            scheduler.step(monitor_loss)
            row = {
                "epoch": int(epoch),
                "train_loss": float(np.mean(losses)),
                **validation_metrics,
                "lr": float(optimizer.param_groups[0]["lr"]),
            }
            history.append(row)
            write_json(run_dir / "training_history.json", history)
            print(json.dumps(row, sort_keys=True), flush=True)
            if float(validation_metrics["mrr"]) > best:
                best = float(validation_metrics["mrr"])
                best_epoch = int(epoch)
                best_metrics = dict(validation_metrics)
                torch.save({
                    "protocol": PROTOCOL,
                    "method": method,
                    "dataset": args.dataset,
                    "seed": int(args.seed),
                    "epoch": int(epoch),
                    "state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
                    "validation_metrics": best_metrics,
                }, checkpoint_path)
        if best_metrics is None:
            raise RuntimeError("no checkpoint selected")
        completion = {
            "protocol": PROTOCOL,
            "training_complete": True,
            "method": method,
            "dataset": args.dataset,
            "seed": int(args.seed),
            "best_epoch": best_epoch,
            "best_validation_mrr": best,
            "validation_metrics": best_metrics,
            "checkpoint": checkpoint_path.name,
            "checkpoint_sha256": sha256_file(checkpoint_path),
            "test_evaluation": "deferred",
            "test_trajectories_loaded": False,
        }
        write_json(run_dir / "validation_metrics.json", best_metrics)
        write_json(complete_path, completion)
        print(json.dumps(completion, indent=2, sort_keys=True))
        return

    if not complete_path.exists() or not checkpoint_path.exists():
        raise FileNotFoundError("sealed training completion/checkpoint missing")
    output_path = run_dir / "test_metrics.json"
    predictions_path = run_dir / "test_predictions.npz"
    if output_path.exists() or predictions_path.exists():
        raise FileExistsError("held-out test artifact already exists; refusing repeated test evaluation")
    complete = json.loads(complete_path.read_text(encoding="utf-8"))
    if sha256_file(checkpoint_path) != complete["checkpoint_sha256"]:
        raise RuntimeError("checkpoint SHA mismatch")
    selected = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(selected["state_dict"], strict=True)
    test_queries = load_queries(test_path, "test")
    if len(test_queries["users"]) and int(test_queries["users"].max()) >= num_users:
        raise RuntimeError("test contains user id absent from train embedding range")
    metrics, predictions = evaluate_queries(method, model, assets, test_queries, device, args.eval_user_batch, True)
    assert predictions is not None
    np.savez_compressed(
        predictions_path,
        labels=test_queries["labels"],
        ranks=predictions["ranks"],
        top20=predictions["top20"],
        series_id=test_queries["series_id"],
        target_offset=test_queries["target_offset"],
        query_ids=test_queries["query_ids"],
        query_identity_sha256=np.asarray(test_queries["query_identity_sha256"]),
    )
    result = {
        "protocol": f"{PROTOCOL}_evaluate_only",
        "training_protocol": PROTOCOL,
        "method": method,
        "dataset": args.dataset,
        "seed": int(args.seed),
        "checkpoint": checkpoint_path.name,
        "checkpoint_sha256": complete["checkpoint_sha256"],
        "metrics": metrics,
        "predictions": predictions_path.name,
        "predictions_sha256": sha256_file(predictions_path),
        "query_identity_sha256": test_queries["query_identity_sha256"],
        "test_file_sha256": sha256_file(test_path),
        "test_evaluation_count_for_this_run": 1,
        "test_trajectories_loaded": True,
        "static_catalog_attributes_accessed_from_test_container_during_training": True,
        "official_source": manifest["official_source"],
        "evaluator_source_sha256": sha256_file(Path(__file__).resolve()),
    }
    write_json(output_path, result)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
