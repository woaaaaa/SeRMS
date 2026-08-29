# SeRMS

Official reproducibility materials for **Semantic-Regularized Multi-Granularity Spatial Representation Learning for Next POI Recommendation (SeRMS)**.

SeRMS combines four components for next-POI ranking:

- **MLGE**: multi-level coordinate-aligned geographic encoding;
- **SDSM**: query-conditioned candidate semantic calibration;
- **TPM**: personalized training-history log-lift prior;
- **DIN**: shared-head latent intent routing and residual adaptation.

This repository provides the result-producing SeRMS source, portable training/evaluation entry points, the common full-catalog evaluation protocol, baseline provenance, dataset/split identities, and lightweight result/audit records used to reproduce the reported experiments.

## Repository structure

```text
SeRMS/
├── exact_source/          # Audited SeRMS trainer/evaluator and core model code
├── SeRMS_fixed/           # Supporting model, preprocessing, and experiment modules
├── portable/              # Repository-root-aware train/evaluate launchers
├── baselines/             # Common-interface baseline evaluation utilities
├── audit/                 # Result tables, provenance, split hashes, and diagnostics
├── receipts/              # Lightweight per-run evaluation receipts
├── config/                # Dataset configuration files
├── params/pythia-70M/     # Transformer architecture configuration
├── DATA.md                # Dataset placement and redistribution notes
├── requirements.txt
└── README.md
```

## Environment

Recommended environment:

- Python >= 3.8
- PyTorch >= 1.12
- CUDA >= 11.3 when using a GPU

Install Python dependencies with:

```bash
pip install -r requirements.txt
```

## Data

The experiments use Gowalla (GOW), WeePlace (WEE), Brightkite (BKC), and Foursquare Tokyo (TKY). Dataset files are not redistributed through this repository. See [`DATA.md`](DATA.md) for the expected directory layout and the published split hashes used to verify prepared data.

## Training

A portable training entry point is provided at `portable/train.py`. For example:

```bash
python portable/train.py \
  --dataset www_TKY \
  --seed 202761 \
  --arm full \
  --device cuda:0 \
  --model_path params/pythia-70M \
  --output_dir outputs/serms_official_v1
```

The training entry point exposes the full SeRMS configuration as `--arm full` and the matched ablation arms used by the corresponding experiments.

## Evaluation

The portable evaluate-only entry point is `portable/evaluate.py`. The common evaluation protocol is:

- chronological train/validation/test partitioning with complete session boundaries;
- checkpoint selection using train/validation only;
- held-out test evaluation after model selection;
- Accuracy@K over the complete candidate POI catalog;
- exact MRR as reciprocal rank over the complete candidate catalog, without top-K truncation.

The reported main-table values are three-seed mean ± sample standard deviation.

## Reproducibility records

Key machine-readable records are under `audit/`:

- `BASELINE_PROVENANCE.md`: method-level implementation identity and adaptation disclosure;
- `final_main_table_20260829.csv`: reported three-seed overall-performance values;
- `dataset_split_manifest.csv`: dataset sizes, split proportions, and split-file SHA-256 hashes;
- `mobilityllm_final_three_seed_20260829.csv`: final task-aligned MobilityLLM results;
- `a_at_k_tie_audit_summary_20260828.csv`: Accuracy@K cutoff-tie audit;
- `din_lambda_fixed_dropout_20260828.csv`: DIN regularization sensitivity;
- `mainpath_sensitivity.csv`: main-path sensitivity records;
- `final_figure_provenance_20260829.csv`: figure-source identities and hashes;
- `serms_gow_runtime_benchmark_20260829.json`: GOW runtime/footprint measurement.

Rows marked `A` in the baseline provenance use a documented task or scoring-interface adaptation under the common chronological full-catalog next-POI protocol. The marker denotes the comparison interface, not an approximate metric.

## Baseline implementation notes

The provenance file records the implementation boundary for every baseline. In particular:

- MobilityLLM uses the causal task-aligned interface with observed `X_tau` only, zero skipped held-out queries, and exact full-catalog MRR;
- ASTHL and DCHL use their source-pinned released user-level scorers under the common evaluation protocol;
- LSTPM, Flashback, MTNet, ASTHL, and DCHL are tied to pinned released-source identities recorded in the provenance file.

## Scope

The repository is intended to make the reported SeRMS experiments and comparison protocol inspectable and reproducible. Large third-party datasets and model checkpoints are not redistributed when their original terms or file sizes make repository hosting inappropriate. Hashes and expected identities are supplied for verification instead.
