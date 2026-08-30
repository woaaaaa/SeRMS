# Data preparation and placement

SeRMS experiments use the processed Gowalla (GOW), WeePlace (WEE), Brightkite (BKC), and Foursquare Tokyo (TKY) dataset package released with MobilityLLM. The upstream code/data release is `LetianGong/Mobility-LLM` (source checkout used for data acquisition: commit `c3628fbc8dba541387e3df61ee9932ae7c02df01`). Its README provides download links for the processed dataset package and instructs users to place the archives under `MobilityLLM/data/new_datasets/`.

The large processed archives are not duplicated in this GitHub repository. Instead, this release identifies every archive used by the reported experiments with SHA-256 so that a downloaded upstream package can be checked against the exact experimental inputs.

## Upstream processed dataset

- Upstream project: `https://github.com/LetianGong/Mobility-LLM`
- Processed-data instructions: see the `Datasets` section of the upstream README. It provides OneDrive and Baidu NetDisk download routes for the processed GOW/WEE/BKC/TKY package.
- Local source checkout used when the experimental data package was acquired: `c3628fbc8dba541387e3df61ee9932ae7c02df01`.

The SHA-256 manifest in this repository, rather than a mutable download URL, defines the exact processed archives used for the reported SeRMS results.

## Expected layout

Place prepared split files under:

```text
data/
└── new_datasets/
    ├── train_<dataset-stem>.npz
    ├── val_<dataset-stem>.npz
    ├── test_<dataset-stem>.npz
    └── category_<dataset-stem>.npz
```

The dataset stem is constructed from the dataset name and the preprocessing parameters stored in `config/`.

The configurations used by the released code are:

```text
config/MobilityLLM_gow_POI.conf
config/MobilityLLM_wee_POI.conf
config/MobilityLLM_bkc_POI.conf
config/MobilityLLM_tky_POI.conf
```

## Split identities

The final evaluation uses chronological partitioning with complete session boundaries. The following values identify the prepared split family used by the reported experiments:

| Dataset | Candidate POIs | Session gap | Train targets | Validation targets | Test targets |
|---|---:|---:|---:|---:|---:|
| GOW | 52,032 | 24 h | 62.15% | 18.80% | 19.05% |
| WEE | 9,295 | 2 h | 56.11% | 20.16% | 23.73% |
| BKC | 3,554 | 24 h | 61.12% | 18.83% | 20.05% |
| TKY | 11,177 | 24 h | 59.38% | 19.75% | 20.87% |

Exact SHA-256 identities for the train/validation/test/category archives are provided in:

`audit/dataset_split_manifest.csv`

Verify a prepared split package with:

```bash
python scripts/verify_data.py --data-root data/new_datasets
```

The verifier requires exactly one train/validation/test/category archive for each dataset token and compares every file byte-for-byte through SHA-256. This release therefore fixes the exact prepared evaluation inputs independently of filesystem names or host machines.

## Upstream processed-data boundary

The released training/evaluation code consumes the processed NPZ split family distributed with MobilityLLM rather than reconstructing that upstream processed artifact from raw check-in dumps. Download the processed dataset package through the links provided by the upstream MobilityLLM README, place the files under `data/new_datasets/`, and run the SHA-256 verifier above. The published hashes are the authoritative identity of the exact archives used for the reported SeRMS experiments.

## Evaluation boundary

Validation and held-out test evaluation use the complete candidate POI catalog. Checkpoint selection uses train/validation only. Held-out test trajectories are accessed only during final evaluation.
