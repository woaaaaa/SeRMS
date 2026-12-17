# SeRMS

Official reproducibility materials for **Semantic-Regularized Multi-Granularity Spatial Representation Learning for Next POI Recommendation (SeRMS)**.

SeRMS explicitly captures the next-POI distribution of each user by decomposing its posterior into a personal prior and a part shared by all users. Two components provide these parts:

TPM (training-history preference memory) computes the personal prior in closed form from shrunk visit counts;
MLGE (multi-granularity geohash encoder) lets nearby POIs share representations through nested geohash cells.

The prediction layer also contains a category score, and the trajectory encoder ends with a residual expert layer. In the code and in the records under audit/, these two parts keep their earlier names SDSM and DIN.

This repository provides the result-producing SeRMS source, portable training/evaluation entry points, the common full-catalog evaluation protocol, baseline implementation/provenance records, dataset/split identities, run-level receipts, and machine-readable source data for the reported experiments.

## Repository structure

```text
SeRMS/
├── exact_source/          # Audited SeRMS trainer/evaluator and core model code
├── SeRMS_fixed/           # Supporting model, preprocessing, and experiment modules
├── portable/              # Repository-root-aware train/evaluate launchers
├── baselines/             # Baseline runners, source pins, and protocol notes
├── audit/                 # Result tables, provenance, split hashes, and diagnostics
├── evidence/              # Figure/mechanism source data
├── receipts/              # Lightweight per-run evaluation receipts
├── scripts/               # Data/release verification utilities
├── config/                # Dataset configuration files
├── params/pythia-70M/     # Transformer architecture configuration
├── DATA.md                # Dataset placement and split verification notes
├── SOURCE_IDENTITY.md     # Sealed-run and portable-release source hashes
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

The experiments use the processed Gowalla (GOW), WeePlace (WEE), Brightkite (BKC), and Foursquare Tokyo (TKY) package released with MobilityLLM. The large upstream archives are not duplicated here. [`DATA.md`](DATA.md) records the upstream source, expected directory layout, and SHA-256 identities of the exact train/validation/test/category archives used by SeRMS. After downloading the upstream processed package, verify it with `python scripts/verify_data.py --data-root data/new_datasets`.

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

The reported main-table values are three-seed mean ± sample standard deviation. The retained SeRMS run-level evidence mirrored in this release is indexed under `receipts/serms/`; it records checkpoint hashes, split hashes, validation/test metrics, and causal-invariance status without requiring large checkpoint binaries in GitHub.

## Reproducibility records

Key machine-readable records are under `audit/`:

- `BASELINE_PROVENANCE.md`: method-level implementation identity and adaptation disclosure;
- `final_main_table_20260829.csv`: reported three-seed overall-performance values;
- `dataset_split_manifest.csv`: dataset sizes, split proportions, and split-file SHA-256 hashes;
- `mobilityllm_final_three_seed_20260829.csv`: final task-aligned MobilityLLM results;
- `a_at_k_tie_audit_summary_20260828.csv`: Accuracy@K cutoff-tie audit;
- `adapted_bundle_equivalence_20260830.csv`: sealed-source/public-copy equivalence check for the 11 adapted implementations;
- `din_lambda_fixed_dropout_20260828.csv`: DIN regularization sensitivity;
- `mainpath_sensitivity.csv`: main-path sensitivity records;
- `final_figure_provenance_20260829.csv`: figure-source identities and hashes;
- `serms_gow_runtime_benchmark_20260829.json`: GOW runtime/footprint measurement.

Additional manuscript source data are under `evidence/`, including the component ablation, sensitivity, MLGE correspondence, TPM, and cross-module mechanism records.

Rows marked `A` in the baseline provenance use a documented task or scoring-interface adaptation under the common chronological full-catalog next-POI protocol. The marker denotes the comparison interface, not an approximate metric.

## Baseline implementation notes

`baselines/README.md` describes the runnable common-interface utilities, the vendored adapted implementations, and source-pinned comparison identities. Final compact per-seed receipts for the 11 common-interface adapted baselines are under `receipts/adapted_baselines/`; source-pinned method identities and available run records are organized under `baselines/source_pins.csv` and `receipts/source_pinned/`. The provenance file records the implementation boundary for every baseline. In particular:

- MobilityLLM uses the causal task-aligned interface with observed `X_tau` only, zero skipped held-out queries, and exact full-catalog MRR;
- ASTHL and DCHL use their source-pinned released user-level scorers under the common evaluation protocol;
- LSTPM, Flashback, MTNet, ASTHL, and DCHL are tied to pinned released-source identities recorded in the provenance file.

## Scope

The repository is intended to make the reported SeRMS implementation, evaluation boundary, retained run evidence, and comparison protocol inspectable and runnable with the upstream processed split files. Large third-party datasets and checkpoint binaries are not duplicated when their original release or file size makes repository hosting inappropriate. Exact dataset identities, checkpoint hashes, source pins, per-seed metrics, and machine-readable evidence are supplied instead.
