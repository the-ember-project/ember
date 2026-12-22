# bbh-router-3b: Qwen2.5-3B CoT greedy reference for bbh-router

Part of `../bbh-router/` (see its `## Prediction`, R1). Separate folder only so the Modal and Kaggle jobs don't share a
gpu-output/. `run3b.py` = bbh-match3b/run3b.py with only the S3G arm, seed 9731; `run.py` = bbh-hybrid-swap/run.py with the
split un-swapped, so 'held' = bbh-hybrid's held halves (2662 items; uid match verified in FAKE mode, session #97).

## Prediction
See `../bbh-router/README.md` (R1–R3, validity: S3G unparsed ≤ 25%). Expected S3G macro 57–61.
