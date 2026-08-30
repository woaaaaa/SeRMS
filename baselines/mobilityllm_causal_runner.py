from __future__ import annotations

import argparse
import configparser
import hashlib
import importlib
import json
import os
import sys
import tempfile
import time
import types
from pathlib import Path

import numpy as np
import torch


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(tmp, path)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["train", "eval"], required=True)
    parser.add_argument("--baseline-root", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--dataset", required=True, choices=["www_GOW", "www_WEE", "www_BKC", "www_TKY"])
    parser.add_argument("--device", default="0")
    parser.add_argument("--seed", type=int, default=202761)
    parser.add_argument("--model-class", default="pythia-70M")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--receipt", required=True)
    parser.add_argument("--expected-val-queries", type=int, required=True)
    parser.add_argument("--expected-test-queries", type=int, required=True)
    return parser.parse_args()


def causal_model_source(path: Path) -> str:
    source = path.read_text(encoding="utf-8")
    native_block = """        # cat locs & taus\n        all_tau = [torch.cat((batch.X_tau[0, :all_len[0] - cur_len[0]], batch.Y_tau[0, :cur_len[0]]), dim=-1)]\n        self.truth_Y_tau = all_tau[0][all_len[0] - cur_len[0]:all_len[0]]\n\n        for i in range(1, batch_size):\n            # taus\n            cur_tau = torch.cat((batch.X_tau[i, :all_len[i] - cur_len[i]], batch.Y_tau[i, :cur_len[i]]), dim=-1)\n            all_tau.append(cur_tau)\n\n            self.truth_Y_tau = torch.cat((self.truth_Y_tau, all_tau[i][all_len[i] - cur_len[i]:all_len[i]]), dim=0)\n\n        all_tau = pad_sequence(all_tau, batch_first=False).to(self.device)\n"""
    causal_block = """        # Causal task alignment: time inputs use observed input-side deltas only.\n        # Y_tau belongs to the event being predicted and is unavailable at query time.\n        all_tau = [batch.X_tau[0, :all_len[0]]]\n        self.truth_Y_tau = None\n        for i in range(1, batch_size):\n            all_tau.append(batch.X_tau[i, :all_len[i]])\n        all_tau = pad_sequence(all_tau, batch_first=False).to(self.device)\n"""
    if source.count(native_block) != 1:
        raise RuntimeError("expected exactly one native Y_tau input block")
    return source.replace(native_block, causal_block, 1)


def install_causal_model(root: Path):
    model_path = root / "model" / "MobilityLLM.py"
    source = causal_model_source(model_path)
    importlib.import_module("model")
    module = types.ModuleType("model.MobilityLLM")
    module.__file__ = str(model_path)
    module.__package__ = "model"
    exec(compile(source, str(model_path), "exec"), module.__dict__, module.__dict__)
    sys.modules["model.MobilityLLM"] = module
    return module, source


def full_catalog_eval_factory(receipt, receipt_path: Path, expected, stage):
    phase_index = {"value": 0}
    phases = ["val", "test"]

    def evaluate(loader, model, downstream="POI", save_filename=None, params_path=None):
        if stage == "train":
            phase = "val"
        else:
            index = phase_index["value"]
            phase = phases[index] if index < len(phases) else f"extra_{index}"
            phase_index["value"] += 1
        hits = np.zeros(20, dtype=np.int64)
        reciprocal_rank_sum = 0.0
        loss_sum = 0.0
        queries = 0
        batches = 0
        max_length = 0
        for batch in loader:
            batches += 1
            sequence_length = int(batch.X_all_loc.shape[1])
            max_length = max(max_length, sequence_length)
            try:
                loss, ranking, _ = model(batch, mode="downstream", downstream=downstream)
            except RuntimeError as error:
                if "out of memory" in str(error).lower():
                    torch.cuda.empty_cache()
                    raise RuntimeError(f"OOM without skipping phase={phase} batch={batches} len={sequence_length}") from error
                raise
            targets = batch.Y_location if downstream == "POI" else batch.X_users
            targets = targets.to(ranking.device).reshape(-1)
            matches = ranking.eq(targets.unsqueeze(1))
            if not bool(matches.any(dim=1).all().item()):
                raise RuntimeError(f"target missing from complete ranking phase={phase} batch={batches}")
            ranks = matches.to(torch.int64).argmax(dim=1) + 1
            count = int(ranks.numel())
            queries += count
            loss_sum += float(loss.detach().cpu().item()) * count
            reciprocal_rank_sum += float(torch.reciprocal(ranks.to(torch.float64)).sum().cpu().item())
            for k in range(1, 21):
                hits[k - 1] += int((ranks <= k).sum().cpu().item())
            del loss, ranking, targets, matches, ranks
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if batches % 50 == 0:
                print(f"MOBILITYLLM_EVAL phase={phase} batches={batches} queries={queries} max_len={max_length}", flush=True)
        metrics = {
            "queries": queries,
            "skipped_queries": 0,
            "batches": batches,
            "max_sequence_length": max_length,
            "loss": loss_sum / max(queries, 1),
            "acc_at_1": float(hits[0] / max(queries, 1)),
            "acc_at_5": float(hits[4] / max(queries, 1)),
            "acc_at_20": float(hits[19] / max(queries, 1)),
            "mrr_full_catalog": reciprocal_rank_sum / max(queries, 1),
        }
        receipt.setdefault("phases", {})[phase] = metrics
        write_json(receipt_path, receipt)
        wanted = expected.get(phase)
        if wanted is not None and queries != wanted:
            raise RuntimeError(f"{phase} coverage mismatch expected={wanted} got={queries}")
        return metrics["loss"], hits.astype(np.float64) / max(queries, 1), metrics["mrr_full_catalog"]

    return evaluate


def make_temp_config(config_path: Path, stage: str) -> str:
    config = configparser.ConfigParser()
    with config_path.open("r", encoding="utf-8") as handle:
        config.read_file(handle)
    config["Training"]["mode"] = "train" if stage == "train" else "test"
    if stage == "train":
        config["Training"]["batch_size"] = "4"
        config["Training"]["train_batch"] = "4"
        config["Training"]["val_batch"] = "1"
        config["Training"]["test_batch"] = "1"
    else:
        for key in ("train_batch", "val_batch", "test_batch", "batch_size"):
            config["Training"][key] = "1"
    handle = tempfile.NamedTemporaryFile(mode="w", suffix=".conf", prefix="mobilityllm_causal_", delete=False)
    with handle:
        config.write(handle)
    return handle.name


def install_train_val_only_loader(root: Path, default_data_root: Path):
    import preprocess.load_data as preprocess
    original = preprocess.load_dataset_for_MobilityLLM

    def loader(name, data_root=None, save_split=False, device=None):
        name0 = name if name.endswith(".npz") else name + ".npz"
        resolved_data_root = Path(data_root) if data_root is not None else default_data_root
        base = resolved_data_root / "new_datasets"
        train_path = base / ("train_" + name0)
        val_path = base / ("val_" + name0)
        test_path = base / ("test_" + name0)
        category_path = base / ("category_" + name0)
        train_archive = dict(np.load(train_path, allow_pickle=True))
        val_archive = dict(np.load(val_path, allow_pickle=True))
        static = np.load(test_path, allow_pickle=True)
        user_count = static["user_cnt"]
        venue_count = static["venue_cnt"]
        feature_category = torch.LongTensor(static["feature_category"])
        feature_lat = torch.LongTensor(static["feature_lat"])
        feature_lng = torch.LongTensor(static["feature_lng"])
        lat_count, lng_count = static["latN"], static["lngN"]
        category_count = static["category_cnt"]
        category_vector = np.load(category_path, allow_pickle=True)["categories"]
        data_train = preprocess.load_data_from_dataset("train", train_archive, device, user_count, venue_count, True, name0, str(resolved_data_root))
        data_val = preprocess.load_data_from_dataset("val", val_archive, device, user_count, venue_count, True, name0, str(resolved_data_root))
        return data_train, data_val, data_val, feature_category, feature_lat, feature_lng, lat_count, lng_count, category_count, category_vector

    preprocess.load_dataset_for_MobilityLLM = loader
    return preprocess, original


def patched_trainer_source(path: Path, stage: str, params_path: Path) -> str:
    source = path.read_text(encoding="utf-8")
    old_path = "params_path = os.path.join('experiments', dataset_name.replace('(', '').replace(')', ''), specific_config)"
    new_path = f"params_path = {str(params_path)!r}"
    if source.count(old_path) != 1:
        raise RuntimeError("trainer params_path patch target not unique")
    source = source.replace(old_path, new_path, 1)
    skip_block = """                if input.X_all_loc.shape[1] >= 700:\n                    print(f'batch: {batch_cnt}, length: {input.X_all_loc.shape[1]}')\n                    continue\n"""
    if source.count(skip_block) != 1:
        raise RuntimeError("trainer long-sequence skip block not found")
    source = source.replace(skip_block, "", 1)
    if stage == "train":
        batch_assignment = "train_batch = batch_size\nval_batch = batch_size\ntest_batch = batch_size"
        batch_replacement = "train_batch = batch_size\nval_batch = 1\ntest_batch = 1"
        if source.count(batch_assignment) != 1:
            raise RuntimeError("trainer batch assignment block not found")
        source = source.replace(batch_assignment, batch_replacement, 1)
    selection = """                if (hit_ratio_val[19] - best_hit20) < 1e-4:\n                    impatient += 1\n                    if best_hit20 < hit_ratio_val[19]:\n                        best_hit20 = hit_ratio_val[19]\n                        best_model = deepcopy(model.state_dict())\n                        best_epoch = epoch\n                else:\n                    best_hit20 = hit_ratio_val[19]\n                    best_model = deepcopy(model.state_dict())\n                    best_epoch = epoch\n                    impatient = 0\n"""
    replacement = """                if (mrr_val - best_hit20) < 1e-12:\n                    impatient += 1\n                    if best_hit20 < mrr_val:\n                        best_hit20 = mrr_val\n                        best_model = deepcopy(model.state_dict())\n                        best_epoch = epoch\n                else:\n                    best_hit20 = mrr_val\n                    best_model = deepcopy(model.state_dict())\n                    best_epoch = epoch\n                    impatient = 0\n"""
    if source.count(selection) != 1:
        raise RuntimeError("trainer validation-selection block not found")
    source = source.replace(selection, replacement, 1)
    if stage == "train":
        marker = "### Evaluation\n"
        if source.count(marker) != 1:
            raise RuntimeError("trainer evaluation marker not unique")
        source = source.split(marker, 1)[0] + "\nprint('MOBILITYLLM_TRAINING_STAGE_COMPLETE', flush=True)\n"
    return source


def main():
    args = parse_args()
    root = Path(args.baseline_root).resolve()
    config_path = Path(args.config).resolve()
    output_dir = Path(args.output_dir).resolve()
    params_path = output_dir / "checkpoint"
    params_path.mkdir(parents=True, exist_ok=True)
    receipt_path = Path(args.receipt).resolve()
    os.chdir(root)
    sys.path.insert(0, str(root))

    _, patched_model_source = install_causal_model(root)
    model_hash = sha256_file(root / "model" / "MobilityLLM.py")
    trainer_path = root / "train_MobilityLLM.py"
    test_path = next((root / "data" / "new_datasets").glob(f"test_{args.dataset}_*.npz"))
    train_path = next((root / "data" / "new_datasets").glob(f"train_{args.dataset}_*.npz"))
    val_path = next((root / "data" / "new_datasets").glob(f"val_{args.dataset}_*.npz"))
    receipt = {
        "status": "running",
        "classification": "A_task_aligned_adapted",
        "stage": args.stage,
        "dataset": args.dataset,
        "seed": args.seed,
        "uses_native_Y_tau": False,
        "time_input": "observed_X_tau_only",
        "zero_skip_required": True,
        "selection_metric": "validation_full_catalog_mrr",
        "train_batch_size": 4 if args.stage == "train" else None,
        "validation_batch_size": 1,
        "test_batch_size": 1,
        "original_model_sha256": model_hash,
        "patched_model_source_sha256": sha256_text(patched_model_source),
        "original_trainer_sha256": sha256_file(trainer_path),
        "config_sha256": sha256_file(config_path),
        "data_sha256": {"train": sha256_file(train_path), "val": sha256_file(val_path), "test": sha256_file(test_path)},
        "test_trajectories_loaded_during_training": False if args.stage == "train" else True,
        "phases": {},
        "started_unix": time.time(),
    }
    write_json(receipt_path, receipt)

    import utils
    evaluator = full_catalog_eval_factory(
        receipt,
        receipt_path,
        {"val": args.expected_val_queries, "test": args.expected_test_queries},
        args.stage,
    )
    utils.get_s_baselines_total_loss_s_for_MobilityLLM_DOWN = evaluator

    original_loader = None
    preprocess_module = None
    if args.stage == "train":
        preprocess_module, original_loader = install_train_val_only_loader(root, root / "data")

    temp_config = make_temp_config(config_path, args.stage)
    source = patched_trainer_source(trainer_path, args.stage, params_path)
    old_argv = sys.argv[:]
    original_torch_load = torch.load

    def mapped_load(*load_args, **load_kwargs):
        load_kwargs.setdefault("map_location", "cuda:" + str(args.device))
        return original_torch_load(*load_args, **load_kwargs)

    torch.load = mapped_load
    try:
        sys.argv = [
            str(trainer_path), "--config", temp_config,
            "--dataroot", str(root / "data") + os.sep,
            "--model_class", args.model_class,
            "--device", str(args.device),
            "--seed", str(args.seed),
        ]
        namespace = {"__name__": "__main__", "__file__": str(trainer_path)}
        exec(compile(source, str(trainer_path), "exec"), namespace, namespace)
        checkpoint = params_path / ("POI_best_" + args.model_class + ".params")
        if not checkpoint.is_file():
            raise RuntimeError("expected checkpoint missing: " + str(checkpoint))
        receipt["checkpoint_sha256"] = sha256_file(checkpoint)
        if args.stage == "train":
            receipt["best_epoch"] = int(namespace.get("best_epoch", -1))
            receipt["best_validation_mrr"] = float(namespace.get("best_hit20", float("nan")))
            receipt["training_complete"] = True
            receipt["test_evaluation_count"] = 0
        else:
            test_metrics = receipt.get("phases", {}).get("test", {})
            if int(test_metrics.get("queries", -1)) != args.expected_test_queries or int(test_metrics.get("skipped_queries", -1)) != 0:
                raise RuntimeError("task-aligned test coverage requirement failed")
            receipt["test_evaluation_count"] = 1
        receipt["status"] = "complete"
        receipt["finished_unix"] = time.time()
        write_json(receipt_path, receipt)
        print(json.dumps(receipt, sort_keys=True), flush=True)
    except Exception as error:
        receipt["status"] = "failed"
        receipt["error"] = repr(error)
        receipt["finished_unix"] = time.time()
        write_json(receipt_path, receipt)
        raise
    finally:
        sys.argv = old_argv
        torch.load = original_torch_load
        if preprocess_module is not None and original_loader is not None:
            preprocess_module.load_dataset_for_MobilityLLM = original_loader
        try:
            os.unlink(temp_config)
        except OSError:
            pass


if __name__ == "__main__":
    main()
