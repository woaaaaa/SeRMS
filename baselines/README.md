# Baseline evaluation utilities

The public release separates self-contained common-interface implementations from source-pinned upstream comparisons.

## Self-contained runners

`strict_baseline_runtime_v2.py` provides the common chronological full-catalog protocol for LSTM and DeepMove. `run_strict_baseline.py` and `evaluate_strict_baseline.py` provide the sealed train/validation and held-out test stages used for their strict receipts.

## Adapted-interface runner

`run_adapted_baseline.py` is the self-contained task/scoring-interface runner for the A-marked adapted family represented by PLSPL, STAN, SimCSE, VaSCL, ReMVC, SML, NSTPP, DSTPP, HMT-GRN, LightMove, and CACSR. The corresponding model implementations are vendored under `adapted_bundle/model/`. The runner uses the shared processed NPZ loader/configuration, records the public runner and model-source SHA-256 identities in each run manifest, selects checkpoints on validation A@20, and computes final complete-catalog Accuracy@K and exact MRR directly from logits. Compact final per-seed receipts for all 132 method-dataset-seed runs are under `../receipts/adapted_baselines/`.

## Source-pinned methods

`source_pins.csv` records immutable upstream commits for LSTPM, Flashback, MTNet, ASTHL, and DCHL. Source-pinned run records are organized under `../receipts/source_pinned/`, while the ASTHL/DCHL source-verifying runner binds the released code identities directly before execution. Method-specific adaptation boundaries and the exact interpretation of the `A` marker are documented in `../audit/BASELINE_PROVENANCE.md`.

`run_source_pinned_hypergraph.py` is the source-verifying ASTHL/DCHL train/evaluate wrapper. It checks the pinned upstream file hashes before execution, constructs train-side graph assets, selects checkpoints on the common validation split, and computes complete-catalog metrics. ASTHL and DCHL remain marked `A` because the released scorer is user-level rather than current-prefix-conditioned; that input boundary is recorded explicitly.

## MobilityLLM

`mobilityllm_causal_runner.py` provides the task-aligned MobilityLLM wrapper used to remove unavailable target-side time input, require zero skipped held-out queries, select by validation full-catalog MRR, and evaluate the complete candidate catalog. The final three-seed task-aligned result records are in `../audit/mobilityllm_final_three_seed_20260829.csv`.
