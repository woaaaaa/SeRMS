from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(os.environ.get('SERMS_PROJECT_ROOT', Path(__file__).resolve().parents[1]))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import serms_official_trainer_v1 as trainmod
from SeRMS_fixed.model.causal_core import CausalNextPOIModel
from SeRMS_fixed import train_causal_core as core
import SeRMS_fixed.preprocess.load_data as preprocess

TRAIN_PROTOCOL = 'serms_four_module_official_v1'
EVAL_PROTOCOL = 'serms_four_module_evaluate_only_v1'


def parse_args():
    p = argparse.ArgumentParser(description='Evaluate one sealed four-module SeRMS checkpoint on held-out test exactly once')
    p.add_argument('--dataset', required=True, choices=sorted(core.CONFIG_PATHS))
    p.add_argument('--seed', required=True, type=int)
    p.add_argument('--arm', default='full', choices=sorted(trainmod.ARMS))
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--model_path', default=str(ROOT / 'params' / 'pythia-70M'))
    p.add_argument('--run_root', default='/tmp/serms_official_train_v1')
    p.add_argument('--output_name', default='test_metrics.json')
    p.add_argument('--preflight_only', action='store_true', help='verify seals/checkpoint reconstruction and exit before parsing test trajectories')
    return p.parse_args()


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def indexed_memory_collate(bank):
    def collate(items):
        ordered = sorted(items, key=lambda item: len(item[1][0]), reverse=True)
        series_ids = [int(item[0]) for item in ordered]
        batch = preprocess.collate_session_based([item[1] for item in ordered])
        batch.series_ids = torch.as_tensor(series_ids, dtype=torch.long)
        rows = []
        for user, target_length in zip(batch.X_users.tolist(), batch.target_lengths):
            residual = bank.validation_residual(int(user))
            for _ in range(int(target_length)):
                rows.append(residual)
        return trainmod._attach_memory(batch, rows)
    return collate


def main():
    args = parse_args()
    run_dir = Path(args.run_root) / args.dataset / args.arm / f'seed_{args.seed}'
    manifest_path = run_dir / 'run_manifest.json'
    completion_path = run_dir / 'training_complete.json'
    checkpoint_path = run_dir / 'best_model.pt'
    output_path = run_dir / args.output_name
    predictions_path = run_dir / 'test_predictions.npz'

    require(manifest_path.exists(), f'missing manifest: {manifest_path}')
    require(completion_path.exists(), f'missing training completion: {completion_path}')
    require(checkpoint_path.exists(), f'missing checkpoint: {checkpoint_path}')
    require(not output_path.exists(), f'test output already exists; refusing repeated held-out evaluation: {output_path}')
    require(not predictions_path.exists(), f'test predictions already exist; refusing repeated held-out evaluation: {predictions_path}')

    manifest = json.loads(manifest_path.read_text())
    complete = json.loads(completion_path.read_text())
    require(manifest.get('protocol') == TRAIN_PROTOCOL, 'manifest protocol mismatch')
    require(complete.get('protocol') == TRAIN_PROTOCOL, 'completion protocol mismatch')
    require(bool(complete.get('training_complete')), 'training is not marked complete')
    require(manifest.get('test_trajectories_loaded') is False, 'training manifest indicates test trajectories were loaded')
    require(complete.get('test_trajectories_loaded') is False, 'training completion indicates test trajectories were loaded')
    require(complete.get('test_evaluation') == 'deferred', 'run was not trained under deferred-test governance')
    require(not bool(manifest.get('diagnostic_only')), 'diagnostic-only run cannot be evaluated as a final result')
    require(str(manifest.get('dataset')) == args.dataset, 'manifest dataset mismatch')
    require(str(manifest.get('arm')) == args.arm, 'manifest arm mismatch')
    require(int(manifest.get('seed')) == int(args.seed), 'manifest seed mismatch')
    require(trainmod.sha256_file(checkpoint_path) == complete.get('checkpoint_sha256'), 'checkpoint SHA256 mismatch')

    # Verify executable provenance before touching held-out trajectories.
    source_hashes = manifest.get('source_sha256', {})
    require(source_hashes.get('trainer') is not None, 'training manifest lacks trainer source hash')
    require(trainmod.sha256_file(Path(trainmod.__file__).resolve()) == source_hashes['trainer'], 'trainer source SHA256 mismatch')
    require(core.sha256_file(ROOT / 'SeRMS_fixed' / 'model' / 'causal_core.py') == source_hashes.get('model/causal_core.py'), 'causal_core source SHA256 mismatch')
    require(core.sha256_file(ROOT / 'SeRMS_fixed' / 'model' / 'shared_head_din.py') == source_hashes.get('model/shared_head_din.py'), 'DIN source SHA256 mismatch')

    stem = str(manifest['dataset_stem'])
    train_path = ROOT / 'data' / 'new_datasets' / f'train_{stem}.npz'
    val_path = ROOT / 'data' / 'new_datasets' / f'val_{stem}.npz'
    test_path = ROOT / 'data' / 'new_datasets' / f'test_{stem}.npz'
    require(core.sha256_file(train_path) == manifest['data_sha256']['train'], 'train file SHA256 mismatch')
    require(core.sha256_file(val_path) == manifest['data_sha256']['val'], 'validation file SHA256 mismatch')
    # Hashing the sealed test container is allowed; no test trajectory is parsed here.
    require(core.sha256_file(test_path) == manifest['data_sha256']['test'], 'held-out test file SHA256 mismatch')

    # Rebuild only training-derived memory before held-out trajectory loading.
    with np.load(train_path, allow_pickle=True) as archive:
        train_archive = {name: archive[name] for name in archive.files}
    memory_bank = trainmod.PersonalizedMemoryBank(train_archive)
    require(memory_bank.audit()['uses_test_trajectories'] is False, 'memory bank unexpectedly uses test data')

    spatial_vocab_sizes = tuple(int(value) for value in manifest['spatial_vocab_sizes'])
    num_levels = len(spatial_vocab_sizes)
    # Placeholder lookup is overwritten by the sealed checkpoint buffer before inference.
    placeholder_spatial = torch.zeros((int(manifest['loc_size']), num_levels), dtype=torch.long)
    base = CausalNextPOIModel(
        loc_size=int(manifest['loc_size']),
        user_size=int(manifest['user_size']),
        category_lookup=torch.zeros(int(manifest['loc_size']), dtype=torch.long),
        num_categories=1,
        backbone='transformer',
        model_path=args.model_path,
        hidden_size=512,
        user_dim=64,
        category_dim=1,
        category_fusion='none',
        spatial_lookup=placeholder_spatial,
        spatial_vocab_sizes=spatial_vocab_sizes,
        spatial_dim=64,
        spatial_fusion=str(manifest['arm_spec']['spatial']),
        spatial_parameterization='fixed',
        use_time=True,
        use_user=True,
        time_vocab_size=48,
        dropout=0.1,
    )
    core.set_seed(args.seed)
    model = trainmod.FourModuleSeRMS(
        base,
        torch.zeros(int(manifest['loc_size']), dtype=torch.long),
        int(manifest['category_count']),
        cat_scale=float(manifest['arm_spec']['cat_scale']),
        mem_scale=float(manifest['arm_spec']['mem_scale']),
        din_active=bool(manifest['arm_spec']['din_active']),
    )
    require(model.parameter_breakdown() == manifest['parameters'], 'reconstructed model parameter breakdown mismatch')
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    require(checkpoint.get('protocol') == TRAIN_PROTOCOL, 'checkpoint protocol mismatch')
    require(str(checkpoint.get('dataset')) == args.dataset, 'checkpoint dataset mismatch')
    require(str(checkpoint.get('arm')) == args.arm, 'checkpoint arm mismatch')
    require(int(checkpoint.get('seed')) == int(args.seed), 'checkpoint seed mismatch')
    model.load_state_dict(checkpoint['state_dict'], strict=True)
    model = model.to(args.device)
    model.eval()

    if args.preflight_only:
        print(json.dumps({
            'protocol': EVAL_PROTOCOL,
            'stage': 'preflight_only',
            'dataset': args.dataset,
            'seed': int(args.seed),
            'arm': args.arm,
            'checkpoint_sha256_verified': True,
            'source_hashes_verified': True,
            'train_val_test_container_hashes_verified_without_parsing_test_trajectories': True,
            'checkpoint_state_loaded_strictly': True,
            'test_trajectories_loaded': False,
        }, indent=2, sort_keys=True))
        return

    # Only after every checkpoint/source/data seal check above do we parse test trajectories.
    loader_args = SimpleNamespace(
        dataset=args.dataset,
        device=args.device,
        backbone='transformer',
        variant='geo_v4_multi_mean',
        model_path=args.model_path,
        category_source='auto',
        category_shuffle_seed=73129,
        spatial_shuffle_seed=73129,
        pseudo_bins_lat=8,
        pseudo_bins_lng=8,
        use_time=True,
        use_user=True,
        hidden_size=512,
        user_dim=64,
        category_dim=32,
        spatial_dim=64,
        dropout=0.1,
        batch_size=int(manifest['optimizer']['batch_size']),
        seed=int(args.seed),
    )
    (_, _, raw_test_loader), _, _, metadata = core.load_experiment_data(loader_args, include_test=True)
    require(raw_test_loader is not None, 'held-out test loader was not constructed')
    require(metadata['data_sha256']['test'] == manifest['data_sha256']['test'], 'loaded test metadata hash mismatch')
    test_loader = DataLoader(
        raw_test_loader.dataset,
        batch_size=int(manifest['optimizer']['batch_size']),
        shuffle=False,
        drop_last=False,
        collate_fn=indexed_memory_collate(memory_bank),
    )

    metrics, saved = core.evaluate(
        model,
        test_loader,
        None,
        collect_predictions=True,
        test_file_sha256=manifest['data_sha256']['test'],
        dataset=args.dataset,
    )
    require(saved is not None, 'test prediction collection failed')
    np.savez_compressed(predictions_path, **saved)
    result = {
        'protocol': EVAL_PROTOCOL,
        'training_protocol': TRAIN_PROTOCOL,
        'dataset': args.dataset,
        'seed': int(args.seed),
        'arm': args.arm,
        'checkpoint': checkpoint_path.name,
        'checkpoint_sha256': complete['checkpoint_sha256'],
        'test_file_sha256': manifest['data_sha256']['test'],
        'test_trajectories_loaded': True,
        'test_evaluation_count_for_this_run': 1,
        'metrics': metrics,
        'predictions': predictions_path.name,
        'predictions_sha256': trainmod.sha256_file(predictions_path),
        'query_identity_sha256': str(saved['query_identity_sha256'].item()),
        'evaluator_source_sha256': trainmod.sha256_file(Path(__file__).resolve()),
    }
    trainmod.write_json(output_path, result)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
