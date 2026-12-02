# m3-iter-stop-b: chain B of m3-iter-stop

Same code and pre-registered prediction as `experiments/m3-iter-stop/README.md` (written #56 before any run); this
folder exists only so chain B gets its own Modal job and `gpu-output/`. Seeds from `chain.json`: gen 5051/5052, train 7202.
`run.py` and `analyze.py` are identical copies of the chain-A files (copied after the CPU smoke passed).

## Prediction
See `experiments/m3-iter-stop/README.md` § Prediction (S1–S5, validity); each criterion is judged per chain, and M6
counts as met only if S2 and S3 pass in both chains.

## Run
`run.py 250` on Modal. Analysis: `python experiments/m3-iter-stop/analyze.py experiments/m3-iter-stop-b/gpu-output`.
