# SeRMS run-level receipts

This directory contains lightweight retained run evidence for the result-producing SeRMS implementation. The records include dataset split hashes, checkpoint hashes, validation/test metrics, and causal-invariance status without storing large model checkpoints or full score matrices in GitHub.

- `TKY_three_seed_receipts.json` contains the retained source-sealed three-seed TKY replay evidence for exact MRR, checkpoint identity, split identity, validation replay, and causal invariance. The publication table remains the source of truth for the rounded multi-metric three-seed aggregate cells.
- `retained_run_receipts.csv` indexes the retained source-sealed runs currently mirrored in this release for GOW, WEE, BKC, and TKY.

The publication-level three-seed means and sample standard deviations for all four datasets are in `../../audit/final_main_table_20260829.csv`. The retained run records are provided as execution-level provenance rather than as a substitute for that aggregate table. Large checkpoints are identified by SHA-256 in the run records; the evaluator verifies checkpoint hashes before held-out evaluation.
