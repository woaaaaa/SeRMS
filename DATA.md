# Data preparation and placement

SeRMS experiments use four public check-in datasets: Gowalla (GOW), WeePlace (WEE), Brightkite (BKC), and Foursquare Tokyo (TKY).

The prepared dataset files used in the experiments are not stored in this GitHub repository because the complete split package is large and redistribution should follow the terms of the original dataset sources.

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

Exact SHA-256 identities for the train/validation/test split files are provided in:

`audit/dataset_split_manifest.csv`

Verify a prepared split package with:

```bash
python scripts/verify_data.py --data-root data/new_datasets
```

The verifier requires exactly one train/validation/test archive for each dataset token and compares every file byte-for-byte through SHA-256. This release therefore fixes the exact prepared evaluation inputs independently of filesystem names or host machines.

## Preparation boundary

The released training/evaluation code consumes the prepared NPZ split family identified above. The complete raw-data-to-NPZ transformation is not reconstructed in this repository; users starting from raw check-in dumps should prepare the same split family and use the SHA-256 verifier before running the benchmark. The published hashes are the authoritative identity of the data used for the reported results.

## Evaluation boundary

Validation and held-out test evaluation use the complete candidate POI catalog. Checkpoint selection uses train/validation only. Held-out test trajectories are accessed only during final evaluation.
