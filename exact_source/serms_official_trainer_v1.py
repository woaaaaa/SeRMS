from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, Dataset

ROOT = Path(os.environ.get('SERMS_PROJECT_ROOT', Path(__file__).resolve().parents[1]))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import SeRMS_fixed.preprocess.load_data as preprocess
from SeRMS_fixed.model.causal_core import CausalNextPOIModel
from SeRMS_fixed.model.shared_head_din import SharedHeadDINCore
import SeRMS_fixed.train_catalog_calibration_decomposition_nested as catmod
from SeRMS_fixed import train_causal_core as core

PROTOCOL = 'serms_four_module_official_v1'
CAT_SCALE = 0.2
MEM_SCALE = 0.4
GAMMA = 25.0
DIN_LAMBDA = 0.1
DIN_K = 4

ARMS = {
    'full': {'spatial': 'mean', 'cat_scale': CAT_SCALE, 'mem_scale': MEM_SCALE, 'din_active': True},
    'wo_mlge': {'spatial': 'off', 'cat_scale': CAT_SCALE, 'mem_scale': MEM_SCALE, 'din_active': True},
    'wo_sdsm': {'spatial': 'mean', 'cat_scale': 0.0, 'mem_scale': MEM_SCALE, 'din_active': True},
    'wo_tpm': {'spatial': 'mean', 'cat_scale': CAT_SCALE, 'mem_scale': 0.0, 'din_active': True},
    'wo_din': {'spatial': 'mean', 'cat_scale': CAT_SCALE, 'mem_scale': MEM_SCALE, 'din_active': False},
    # Reviewer-1 control: retain the identical parameter graph but deactivate
    # all four proposed SeRMS signals, isolating the causal sequence backbone.
    'backbone_only': {'spatial': 'off', 'cat_scale': 0.0, 'mem_scale': 0.0, 'din_active': False},
}


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding='utf-8')
    os.replace(tmp, path)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


class IndexedDataset(Dataset):
    def __init__(self, dataset):
        self.dataset = dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        return int(index), self.dataset[index]


class PersonalizedMemoryBank:
    """Train-input-only user/global log-lift memory.

    Training queries use leave-one-complete-series-out counts. Validation uses
    all train-input counts. No train targets, validation trajectories, or test
    trajectories are used to construct the memory.
    """

    def __init__(self, train_archive):
        self.users = np.asarray(train_archive['trainX_users'], dtype=np.int64)
        self.locations = train_archive['trainX_locations']
        self.target_lengths = np.asarray(train_archive['trainX_target_lengths'], dtype=np.int64)
        self.global_counts = Counter()
        self.user_counts = defaultdict(Counter)
        self.series_counts = {}
        self.total = 0
        self.train_cache = {}
        self.user_cache = {}
        for index in range(len(self.locations)):
            user = int(self.users[index])
            counts = Counter()
            for raw_location in self.locations[index]:
                location = int(raw_location)
                self.global_counts[location] += 1
                self.user_counts[user][location] += 1
                counts[location] += 1
                self.total += 1
            self.series_counts[index] = counts

    @staticmethod
    def _subtract(full, minus):
        return {
            int(location): int(count) - int(minus.get(location, 0))
            for location, count in full.items()
            if int(count) - int(minus.get(location, 0)) > 0
        }

    @staticmethod
    def _loglift(user_counts, global_counts, global_total):
        ids, values = [], []
        if global_total <= 0:
            return np.zeros(0, np.int64), np.zeros(0, np.float32)
        for location, count in user_counts.items():
            global_count = int(global_counts.get(int(location), 0))
            if int(count) <= 0 or global_count <= 0:
                continue
            p_location = float(global_count) / float(global_total)
            ids.append(int(location))
            values.append(math.log1p(float(count) / (GAMMA * p_location)))
        return np.asarray(ids, np.int64), np.asarray(values, np.float32)

    def training_residual(self, series_index):
        series_index = int(series_index)
        if series_index in self.train_cache:
            return self.train_cache[series_index]
        user = int(self.users[series_index])
        held_out = self.series_counts[series_index]
        user_counts = self._subtract(self.user_counts[user], held_out)
        global_counts = self._subtract(self.global_counts, held_out)
        global_total = self.total - int(sum(held_out.values()))
        result = self._loglift(user_counts, global_counts, global_total)
        self.train_cache[series_index] = result
        return result

    def validation_residual(self, user):
        user = int(user)
        if user not in self.user_cache:
            self.user_cache[user] = self._loglift(
                self.user_counts.get(user, {}), self.global_counts, self.total
            )
        return self.user_cache[user]

    def target_count(self, series_index):
        return int(self.target_lengths[int(series_index)])

    def audit(self):
        return {
            'source': 'trainX_locations only',
            'uses_train_targets': False,
            'uses_validation_trajectories': False,
            'uses_test_trajectories': False,
            'training_memory': 'leave-one-complete-series-out',
            'validation_memory': 'all trainX input counts',
            'gamma': GAMMA,
            'num_training_series': int(len(self.locations)),
            'num_users_with_history': int(len(self.user_counts)),
            'num_input_events': int(self.total),
        }


def _pad_memory(rows):
    width = max([len(ids) for ids, _ in rows] + [1])
    ids = np.zeros((len(rows), width), dtype=np.int64)
    values = np.zeros((len(rows), width), dtype=np.float32)
    mask = np.zeros((len(rows), width), dtype=np.bool_)
    for row, (row_ids, row_values) in enumerate(rows):
        length = len(row_ids)
        if length:
            ids[row, :length] = row_ids
            values[row, :length] = row_values
            mask[row, :length] = True
    return ids, values, mask


def _attach_memory(batch, rows):
    if len(rows) != int(batch.Y_location.numel()):
        raise RuntimeError(f'memory/target alignment mismatch: {len(rows)} != {int(batch.Y_location.numel())}')
    ids, values, mask = _pad_memory(rows)
    device = batch.X_all_loc.device
    batch.mem_ids = torch.as_tensor(ids, dtype=torch.long, device=device)
    batch.mem_vals = torch.as_tensor(values, dtype=torch.float32, device=device)
    batch.mem_mask = torch.as_tensor(mask, dtype=torch.bool, device=device)
    return batch


def training_collate(bank):
    def collate(items):
        ordered = sorted(items, key=lambda item: len(item[1][0]), reverse=True)
        series_indices = [int(item[0]) for item in ordered]
        batch = preprocess.collate_session_based([item[1] for item in ordered])
        rows = []
        for series_index in series_indices:
            residual = bank.training_residual(series_index)
            for _ in range(bank.target_count(series_index)):
                rows.append(residual)
        return _attach_memory(batch, rows)
    return collate


def validation_collate(bank):
    def collate(items):
        batch = preprocess.collate_session_based(items)
        rows = []
        for user, target_length in zip(batch.X_users.tolist(), batch.target_lengths):
            residual = bank.validation_residual(int(user))
            for _ in range(int(target_length)):
                rows.append(residual)
        return _attach_memory(batch, rows)
    return collate


class FourModuleSeRMS(nn.Module):
    def __init__(self, base, category_lookup, num_categories, *, cat_scale, mem_scale, din_active):
        super().__init__()
        self.base = base
        self.loc_size = int(base.loc_size)
        self.hidden_size = int(base.hidden_size)
        self.cat_scale = float(cat_scale)
        self.mem_scale = float(mem_scale)
        self.din_active = bool(din_active)
        self.din = SharedHeadDINCore(self.hidden_size, DIN_K, DIN_LAMBDA)
        self.register_buffer('category_lookup', category_lookup.long(), persistent=True)
        classifier_dim = self.hidden_size + int(base.user_embedding.embedding_dim)
        self.category_head = nn.Linear(classifier_dim, int(num_categories))
        self.category_norm = nn.LayerNorm(int(num_categories))

    def encode_sequence(self, *args, **kwargs):
        return self.base.encode_sequence(*args, **kwargs)

    def forward(self, batch, mode='train'):
        device = batch.X_all_loc.device
        lengths = torch.as_tensor(batch.X_lengths, dtype=torch.long, device=device)
        target_lengths = torch.as_tensor(batch.target_lengths, dtype=torch.long, device=device)
        sequence = self.base.encode_sequence(batch.X_all_loc, batch.X_all_tim, lengths)
        hidden = self.base._target_suffix(sequence, lengths, target_lengths)

        if self.din_active:
            intent_hidden, diagnostics = self.din(hidden)
        else:
            intent_hidden = hidden
            zero = hidden.new_zeros(())
            diagnostics = {
                'orthogonality': zero,
                'diversity': zero,
                'alpha': hidden.new_zeros((hidden.size(0), 1)),
                'router_prob': None,
            }

        user_embedding = self.base.user_embedding(batch.X_users.long())
        repeated_user = torch.repeat_interleave(user_embedding, target_lengths, dim=0)
        classifier_hidden = torch.cat([intent_hidden, repeated_user], dim=-1)
        logits = self.base.classifier(classifier_hidden)

        category_logits = self.category_norm(self.category_head(classifier_hidden))
        logits = logits + self.cat_scale * category_logits[:, self.category_lookup]

        memory_bonus = torch.zeros_like(logits)
        memory_ids = batch.mem_ids.long().clamp(0, self.loc_size - 1)
        memory_bonus.scatter_add_(
            1,
            memory_ids,
            batch.mem_vals * batch.mem_mask.to(batch.mem_vals.dtype),
        )
        logits = logits + self.mem_scale * memory_bonus

        output = {
            'logits': logits,
            'router_prob': diagnostics.get('router_prob'),
            'fusion_alpha': diagnostics.get('alpha'),
        }
        if mode == 'train':
            ce = F.cross_entropy(logits, batch.Y_location.long())
            din_loss = diagnostics['orthogonality'] + diagnostics['diversity']
            output['poi_ce'] = ce
            output['din_loss'] = din_loss
            output['loss'] = ce + (DIN_LAMBDA * din_loss if self.din_active else 0.0)
        return output

    def parameter_breakdown(self):
        return {
            'total': int(sum(parameter.numel() for parameter in self.parameters())),
            'trainable': int(sum(parameter.numel() for parameter in self.parameters() if parameter.requires_grad)),
            'mlge': int(sum(parameter.numel() for parameter in self.base.spatial_fusion.parameters())),
            'sdsm': int(sum(parameter.numel() for module in (self.category_head, self.category_norm) for parameter in module.parameters())),
            'din': int(sum(parameter.numel() for parameter in self.din.parameters())),
        }


def parse_args():
    parser = argparse.ArgumentParser(description='Frozen four-module SeRMS official validation trainer')
    parser.add_argument('--dataset', required=True, choices=sorted(core.CONFIG_PATHS))
    parser.add_argument('--seed', required=True, type=int)
    parser.add_argument('--arm', default='full', choices=sorted(ARMS))
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--model_path', default=str(ROOT / 'params' / 'pythia-70M'))
    parser.add_argument('--output_dir', default=str(ROOT / 'SeRMS_fixed' / 'causal_runs' / 'serms_official_v1'))
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--patience', type=int, default=8)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--weight_decay', type=float, default=1e-4)
    parser.add_argument('--audit_only', action='store_true')
    return parser.parse_args()


def main():
    args = parse_args()
    spec = ARMS[args.arm]
    core.set_seed(args.seed)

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
        batch_size=args.batch_size,
        seed=args.seed,
    )
    (base_train_loader, base_val_loader, test_loader), _, spatial_bundle, metadata = core.load_experiment_data(
        loader_args, include_test=False
    )
    if test_loader is not None:
        raise RuntimeError('official trainer must not construct test trajectories')

    train_data = base_train_loader.dataset
    val_data = base_val_loader.dataset
    train_archive_path = ROOT / 'data' / 'new_datasets' / f"train_{metadata['dataset_stem']}.npz"
    with np.load(train_archive_path, allow_pickle=True) as archive:
        train_archive = {name: archive[name] for name in archive.files}
    memory_bank = PersonalizedMemoryBank(train_archive)
    category_lookup, category_meta = catmod.load_static_categories(metadata['dataset_stem'], metadata['loc_size'])

    train_generator = torch.Generator(device='cpu')
    train_generator.manual_seed(int(args.seed))
    train_loader = DataLoader(
        IndexedDataset(train_data),
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=False,
        generator=train_generator,
        collate_fn=training_collate(memory_bank),
    )
    val_loader = DataLoader(
        val_data,
        batch_size=args.batch_size,
        shuffle=False,
        drop_last=False,
        collate_fn=validation_collate(memory_bank),
    )

    spatial_lookup = spatial_bundle['unshuffled_lookup']
    spatial_vocab_sizes = tuple(len(vocabulary) for vocabulary in spatial_bundle['vocabularies'])
    base = CausalNextPOIModel(
        loc_size=metadata['loc_size'],
        user_size=metadata['user_size'],
        category_lookup=torch.zeros(metadata['loc_size'], dtype=torch.long),
        num_categories=1,
        backbone='transformer',
        model_path=args.model_path,
        hidden_size=512,
        user_dim=64,
        category_dim=1,
        category_fusion='none',
        spatial_lookup=spatial_lookup,
        spatial_vocab_sizes=spatial_vocab_sizes,
        spatial_dim=64,
        spatial_fusion=spec['spatial'],
        spatial_parameterization='fixed',
        use_time=True,
        use_user=True,
        time_vocab_size=48,
        dropout=0.1,
    )
    core.set_seed(args.seed)
    model = FourModuleSeRMS(
        base,
        category_lookup,
        category_meta['num_categories'],
        cat_scale=spec['cat_scale'],
        mem_scale=spec['mem_scale'],
        din_active=spec['din_active'],
    )
    initialization = core.audit_initial_parameters(model, args.seed)
    model = model.to(args.device)
    causal_audit = core.assert_prefix_invariance(model, val_loader)
    core.set_seed(args.seed)

    run_dir = Path(args.output_dir) / args.dataset / args.arm / f'seed_{args.seed}'
    if run_dir.exists() and (run_dir / 'training_complete.json').exists() and not args.audit_only:
        raise FileExistsError(f'completed run already exists: {run_dir}')
    run_dir.mkdir(parents=True, exist_ok=True)

    manifest = {
        'protocol': PROTOCOL,
        'strict_prefix_only': True,
        'dataset': args.dataset,
        'dataset_stem': metadata['dataset_stem'],
        'seed': int(args.seed),
        'arm': args.arm,
        'arm_spec': dict(spec),
        'selection_split': 'official_validation',
        'selection_metric': 'exact_full_candidate_mrr',
        'test_evaluation_deferred': True,
        'test_trajectories_loaded': False,
        'components': {
            'MLGE': 'fixed p4/p5/p6 coordinate-aligned spatial mean; matched fixed off in wo_mlge',
            'SDSM': 'category catalog calibration; scale=0.2; scale=0 in wo_sdsm',
            'TPM': 'train-input-only personalized log-lift; gamma=25; scale=0.4; scale=0 in wo_tpm',
            'DIN': 'shared-head K=4 intent residual with orthogonality+diversity; inactive in wo_din with parameters retained',
        },
        'memory_audit': memory_bank.audit(),
        'causal_audit': causal_audit,
        'parameters': model.parameter_breakdown(),
        'initial_parameter_sha256': initialization['groups']['all']['sha256'],
        'optimizer': {
            'name': 'AdamW',
            'lr': float(args.lr),
            'weight_decay': float(args.weight_decay),
            'batch_size': int(args.batch_size),
            'epochs': int(args.epochs),
            'patience': int(args.patience),
        },
        'query_counts': metadata['query_counts'],
        'data_sha256': metadata['data_sha256'],
        'category_count': int(category_meta['num_categories']),
        'loc_size': int(metadata['loc_size']),
        'user_size': int(metadata['user_size']),
        'spatial_vocab_sizes': list(spatial_vocab_sizes),
        'source_sha256': {
            'trainer': sha256_file(Path(__file__).resolve()),
            'model/causal_core.py': core.sha256_file(ROOT / 'SeRMS_fixed' / 'model' / 'causal_core.py'),
            'model/shared_head_din.py': core.sha256_file(ROOT / 'SeRMS_fixed' / 'model' / 'shared_head_din.py'),
        },
        'diagnostic_only': bool(args.audit_only),
    }
    write_json(run_dir / 'run_manifest.json', manifest)
    write_json(run_dir / 'causal_invariance.json', causal_audit)
    np.save(run_dir / 'category_lookup.npy', category_lookup.cpu().numpy())
    np.save(run_dir / 'spatial_lookup.npy', spatial_lookup.cpu().numpy())
    if args.audit_only:
        print(json.dumps({'stage': 'audit', **manifest}, indent=2, sort_keys=True))
        return

    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=4, min_lr=1e-6)
    best_score = -math.inf
    best_epoch = -1
    best_metrics = None
    stale = 0
    history = []
    checkpoint_path = run_dir / 'best_model.pt'

    for epoch in range(args.epochs):
        started = time.time()
        model.train()
        total_loss = 0.0
        total_queries = 0
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            output = model(batch, mode='train')
            output['loss'].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            queries = int(batch.Y_location.numel())
            total_queries += queries
            total_loss += float(output['loss'].item()) * queries
        metrics, _ = core.evaluate(model, val_loader, None)
        score = float(metrics['mrr'])
        scheduler.step(score)
        row = {
            'epoch': int(epoch),
            'train_loss': float(total_loss / max(total_queries, 1)),
            'mrr': score,
            'acc1': float(metrics['acc@1']),
            'hr5': float(metrics['hr@5']),
            'hr10': float(metrics['hr@10']),
            'hr20': float(metrics['hr@20']),
            'ndcg10': float(metrics['ndcg@10']),
            'seconds': float(time.time() - started),
        }
        history.append(row)
        write_json(run_dir / 'training_history.json', history)
        print(json.dumps(row, sort_keys=True), flush=True)
        if score > best_score:
            best_score = score
            best_epoch = epoch
            best_metrics = dict(metrics)
            stale = 0
            torch.save(
                {
                    'protocol': PROTOCOL,
                    'dataset': args.dataset,
                    'seed': int(args.seed),
                    'arm': args.arm,
                    'epoch': int(epoch),
                    'state_dict': {name: value.detach().cpu() for name, value in model.state_dict().items()},
                    'validation_metrics': best_metrics,
                    'manifest_sha256_at_save': sha256_file(run_dir / 'run_manifest.json'),
                },
                checkpoint_path,
            )
        else:
            stale += 1
        if stale >= args.patience:
            break

    if best_metrics is None or not checkpoint_path.exists():
        raise RuntimeError('training finished without a selected checkpoint')
    checkpoint_sha = sha256_file(checkpoint_path)
    write_json(run_dir / 'validation_metrics.json', best_metrics)
    training_complete = {
        'protocol': PROTOCOL,
        'training_complete': True,
        'dataset': args.dataset,
        'seed': int(args.seed),
        'arm': args.arm,
        'best_epoch': int(best_epoch),
        'best_validation_mrr': float(best_score),
        'validation_metrics': best_metrics,
        'checkpoint': checkpoint_path.name,
        'checkpoint_sha256': checkpoint_sha,
        'test_evaluation': 'deferred',
        'test_trajectories_loaded': False,
    }
    write_json(run_dir / 'training_complete.json', training_complete)
    manifest['selected_checkpoint'] = {'filename': checkpoint_path.name, 'sha256': checkpoint_sha}
    write_json(run_dir / 'run_manifest.json', manifest)
    print(json.dumps(training_complete, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
