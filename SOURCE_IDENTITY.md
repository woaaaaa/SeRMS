# SeRMS source identity

The run receipts record SHA-256 identities for the source files used by the sealed experiments. The public repository copy keeps the same numerical computation while making the code portable and reviewer-facing.

## Sealed run-time source hashes recorded in receipts

- `causal_core.py`: `207ac31490bec596009ea520829269fdb97559c51937770bc7d3427e90c61245`
- `shared_head_din.py`: `56b786a9431e6d376f156eae89e3ac17db70a215b668d916a33130f7ddca242d`
- `serms_official_trainer_v1.py`: `60bb8b717c027556ba40b7c1db30119e032819504b8358e9f33ef0d7ea90d26b`
- `evaluate_serms_four_module_checkpoint_v1.py`: `94ce3578dc04e338d8166e6499335bb8adc13ba213be77456d28b1afef581221`

## Public release hashes

- `exact_source/causal_core.py`: `b47b5e8126abf80aec0ec324cc91e7639674ac2be1a29ac13b3ed35dadbe4300`
- `exact_source/shared_head_din.py`: `c87e264b4529aa48ffd1f1b2d0e9e59711e91ada2130177fbaeb53271ea56335`
- `exact_source/serms_official_trainer_v1.py`: `6cdbee9b85be9bd6aaadaf2ec687c430177c2837707435475b5f5de255dedde1`
- `exact_source/evaluate_serms_four_module_checkpoint_v1.py`: `5f9aedc6315ce0a174fd3ef493db85c5c6b152a5b9a73e673d70e71a9ae9d230`

The public-copy differences are limited to repository-relative root resolution, reviewer-facing comments/docstrings, and an explicit keyword spelling of the same DIN constructor arguments (`num_intents=4`, `dropout=0.1`). The model equations, tensor operations, loss coefficients, evaluation ranks, and candidate universe are unchanged.
