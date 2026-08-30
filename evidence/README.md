# Manuscript evidence records

This directory contains compact machine-readable source data for the quantitative evidence reported in the SeRMS manuscript. The files are intended to complement the executable source and run receipts without requiring large checkpoints or full prediction-score matrices to be stored in GitHub.

- `mechanism_evidence.csv`: matched multi-seed mechanism effects used to interpret MLGE, SDSM, TPM, DIN, and backbone controls.
- `fig4_wee_ablation_seed202761.json`: held-out WEE component-ablation values, data/source hashes, and checkpoint hashes for the displayed seed-level ablation figure.
- `fig5_sensitivity.csv`: validation source data for the DIN, SDSM, and TPM sensitivity panels.
- `fig6_mlge_source_data.csv`: source data for the MLGE neighborhood/correspondence analysis.
- `fig8_tpm_three_seed.json`: three-seed Full vs. w/o-TPM aggregate values used by the TPM figure.

The final overall-performance table remains `../audit/final_main_table_20260829.csv`. Dataset split identities are fixed by `../audit/dataset_split_manifest.csv`.
