# m3-iter-stop-b: chain B of m3-iter-stop

Same code and pre-registered prediction as `experiments/m3-iter-stop/README.md` (written #56 before any run); this
folder exists only so chain B gets its own Modal job and `gpu-output/`. Seeds from `chain.json`: gen 5051/5052, train 7202.
`run.py` and `analyze.py` are identical copies of the chain-A files (copied after the CPU smoke passed).

## Prediction
See `experiments/m3-iter-stop/README.md` § Prediction (S1–S5, validity); each criterion is judged per chain, and M6
counts as met only if S2 and S3 pass in both chains.

## Run
`run.py 250` on Modal. Analysis: `python experiments/m3-iter-stop/analyze.py experiments/m3-iter-stop-b/gpu-output`.

## Run change (#57)
Moved from Modal to Kaggle (one T4, `run.py 360`) to use idle free quota; Modal now runs m3-dual. Only change:
in-job time budget JOB_MIN default 240 → 340 (T4 is slower). Predictions unchanged. Chain A already failed S2/S3,
so M6 cannot be met in this form; chain B is now a replication of S1/S2/S3.

## Results — chain B (Modal L4, 206 min, $4.15; confirmatory, analysed #58)
This Modal run had already started when #57 moved the folder to Kaggle, so it completed. Its output is kept in
`modal-output/` (moved from `gpu-output/` so the Kaggle run, same seeds on T4, can return separately as a hardware replication).
Full test, n=1319: BASE 69.45; R1p (s40) 73.01 (+3.56, p=.004); R1m 73.77; **R2p (s40) 75.97 (+6.52, p=8e-8)**;
R2 final 66.11 (166 hits); Cp (s60) 73.84 (+4.40).
- S1 PASS (+3.56). **S2 PASS** R2p − R1p +2.96 (111/72, p=0.005). **S3 PASS** (point) R2p − Cp +2.12 (140/112, p=0.089).
  S4 PASS, S5 PASS (14 hits).
- **M6 verdict: not met** — S2/S3 pass in chain B but fail in chain A (−0.08 / +0.61); the criterion needs both.
- Reading (exploratory): R2p lands at ~75–76 in both chains (A 75.13, B 75.97). Round 2 helped in B because B's round 1
  stopped low (s40, 73.0 vs A's 75.2). Consistent with saturation at the level the own vote supports, not with
  compounding beyond it. Pooled over chains R2p − R1p = +1.44, R2p − Cp = +1.37 (two draws only).

## Kaggle hardware replication (T4, same seeds) — INCOMPLETE (#59)
Lost after 340 min: gen0 + R1 training + R1 monitor finished, then the round-2 gen phase was killed (rc=-9) by the
in-job time budget; no test evals. Only usable fact (exploratory): with identical seeds, the T4 run's monitor
trajectory differs from the L4 run (BASE agreement .916 vs .905; R1 pick s60 at .927 vs s40 at .909; final R1 .827 vs
.809), so gen/training are not bit-reproducible across GPUs, and the stopping pick moves by a checkpoint. Chain B's
low R1p on L4 (+3.56, the reason round 2 could "catch up") is therefore partly a draw, consistent with the
saturation reading. Not re-queued: two chains already answer S2/S3, and a full chain does not fit one T4 job.
