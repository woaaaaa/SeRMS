# Baseline Provenance

Date: 2026-08-29

This file maps every baseline row in the reported Overall Performance table to its implementation identity and any task/scoring-interface adaptation. It is intended to make the comparison protocol inspectable without exposing machine-specific paths. The publication table in `final_main_table_20260829.csv` is the numerical source of truth for displayed mean±sample-standard-deviation values.

## Common evaluation protocol

- Train/validation/test partitions are chronological and preserve complete session boundaries.
- Model selection uses train/validation only.
- Held-out test evaluation is performed after checkpoint selection.
- Accuracy@K is computed over the complete candidate POI catalog.
- MRR is exact reciprocal rank over the complete candidate catalog, with no top-K truncation.
- Rows marked `A` use a documented task or scoring-interface adaptation under this common protocol.
- Final table values are three-seed mean±sample standard deviation for every row, including MobilityLLM.

## Method-level provenance

| Method | Marker | Final implementation identity | Adaptation / fairness disclosure |
|---|---|---|---|
| LSTM | none | Audited common-interface recurrent baseline | Common chronological split and complete-catalog evaluator. Per-seed strict receipts are included in this package. |
| DeepMove | none | Audited common-interface DeepMove short/long-history baseline | Batched variable-length session interface under the same split and evaluator. Per-seed strict receipts are included in this package. |
| LightMove | A | Common-interface task adaptation of LightMove | Reimplementation based on the released method. Batched ODE simplification is part of the adaptation and is not presented as an unchanged official implementation. |
| PLSPL | A | Common-interface PLSPL adaptation | Personalized long/short-term preference is retained while the category/task interface is standardized to the common full-catalog next-POI protocol. |
| HMT-GRN | A | Common-interface hierarchical variant | Retains hierarchical region/POI prediction ideas while using a simplified task-aligned implementation under the common query/evaluation protocol. |
| LSTPM | none | Source-pinned released implementation, `NLPWM-WHU/LSTPM@bce2384f33ec3efe08c106033632987d14738abe` | Released current-session and long-term-history mechanism retained. Evaluation uses the common chronological split and complete-catalog evaluator. |
| STAN | A | Common-interface STAN adaptation | Common batched task adaptation under the shared processed splits, candidate catalog, validation selection, and complete-catalog evaluator. Native target-time semantics are not supplied as an additional input. |
| CACSR | A | Common-interface CACSR adaptation | Released/repository-inspired representation-learning path standardized to the common preprocessing, session, and candidate interface. |
| SimCSE | A | Trajectory task transfer of SimCSE-style contrastive representation learning | Contrastive representation-learning objective is attached to the trajectory next-POI prediction interface. |
| VaSCL | A | Trajectory task transfer of VaSCL-style contrastive representation learning | Virtual-augmentation contrastive objective is attached to the common trajectory ranking interface. |
| ReMVC | A | Multi-view representation-learning task transfer | Multi-view representation objective is retained and connected to the common complete-catalog next-POI ranker. |
| SML | A | Self-supervised mobility-learning task transfer | Self-supervised representation objective is retained and connected to the common next-POI classifier. |
| NSTPP | A | Continuous point-process formulation adapted to discrete POI ranking | Output/task interface is adapted to complete-catalog next-POI evaluation. |
| DSTPP | A | Diffusion spatio-temporal point-process formulation adapted to discrete POI ranking | Output/task interface is adapted to complete-catalog next-POI evaluation. |
| MobilityLLM | A | Final causal task-aligned MobilityLLM implementation | Uses observed `X_tau` only, `uses_native_Y_tau=False`, validation full-catalog MRR for selection, zero skipped held-out queries, and exact full-catalog MRR. The final row is three-seed mean±sample SD with no dagger marker. |
| Flashback | none | Source-pinned released implementation, `eXascaleInfolab/Flashback_code@519a4461e88b4a28277f99c6786a01033623070c` | Released spatio-temporal flashback weighting and recurrent prediction are retained; final evaluation uses the common exact full-catalog evaluator. |
| MTNet | none | Source-pinned official implementation, `Skyyyy0920/MTNet@df89523576de453cc9408dc4f7593d624c60c3cd` | Released Mobility Tree and multi-task architecture retained; checkpoint selection is validation-only under the common split. |
| ASTHL | A | Source-pinned `icmpnorequest/ICASSP2024_ASTHL@dda938223d62e39d961ca9e74c73a59da80cbcb0` | Architecture/objective are source-pinned, but the released scorer is user-level. It consumes user identity and train-side graph assets and does **not** consume the current-session prefix. The `A` marker is therefore retained. |
| DCHL | A | Source-pinned `icmpnorequest/SIGIR2024_DCHL@307cadf4fca7d49d71c14ebcb535da7953a51439` | Same user-level scoring limitation as ASTHL. Different queries for the same user reuse user-level candidate scores rather than a current-prefix-conditioned scorer. The `A` marker is retained. |

## Public runner mapping

- `../baselines/strict_baseline_runtime_v2.py` is self-contained for the vendored LSTM and DeepMove implementations under the common complete-catalog protocol.
- `../baselines/run_adapted_baseline.py` and `../baselines/adapted_bundle/model/` provide the self-contained common-interface implementations for the 11 A-marked adapted baselines. Their 132 final method-dataset-seed receipts are mirrored under `../receipts/adapted_baselines/`. `adapted_bundle_equivalence_20260830.csv` records the sealed experiment-source hash, public source hash, exact initialization-state match, and zero forward-output difference for each of the 11 public copies.
- `../baselines/source_pins.csv` records immutable upstream commits for LSTPM, Flashback, MTNet, ASTHL, and DCHL. Source-pinned run records are organized under `../receipts/source_pinned/`, and the ASTHL/DCHL source-verifying runner checks the pinned released source identities before execution.
- LSTM/DeepMove per-run receipts are under `../receipts/run_receipts/`; retained SeRMS source-sealed run-level evidence is under `../receipts/serms/`.

## Final MobilityLLM evidence

The final MobilityLLM row uses three seeds on all four datasets. A compact per-seed receipt table is provided in `mobilityllm_final_three_seed_20260829.csv`. The native MobilityLLM evaluator is kept conceptually separate from this task-aligned row because its skip/top-K behavior is not equivalent to the complete-catalog exact-MRR protocol used in the publication table.

## A@K tie handling

The adapted-baseline tie audit covers 132 method-dataset-seed runs. Only two queries change membership exactly at the A@K cutoff when comparing strict-greater rank membership with explicit `torch.topk` membership. Neither case changes any displayed three-seed mean±sample-SD cell at manuscript precision. The machine-readable summary is `a_at_k_tie_audit_summary_20260828.csv`.

## Scope note

This registry documents implementation identity and adaptation boundaries. It does not imply that all methods share identical internal architectures, losses, or native inputs. The common comparison boundary is the chronological next-POI task, candidate catalog, checkpoint-selection protocol, and final evaluator.
