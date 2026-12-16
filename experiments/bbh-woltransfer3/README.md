# bbh-woltransfer3: is the web_of_lies transfer about task diversity or amount of training?

## Why
Label-free multi-task PAL DPO raises web_of_lies (never trained) by ~+10 (gated/gated2, 8/8 models). woltransfer (#81):
boolean-only (B, 236 pairs, ~30 steps, margin ~5) −4.8, counting-only −1.1. woltransfer2 (#82): mixture minus tracking
(X, 826 pairs, 104 steps, margin 14–18) +8.3 (3/3 seeds > 0); tracking-only −0.3. Diversity and steps are confounded:
every arm that transferred had both ≥4 tasks and ~104 steps. This 2×2 completion separates them.

## Design
- woltransfer2/run.py unchanged except arms and a `--max_pairs` subsample. Fresh gen seed 8311 (train halves of the 6 IN tasks).
- **XS1–XS3** (train seeds 8321–8323): mixture minus tracking, randomly subsampled to **236 pairs**, 2 epochs (~30 steps) =
  B's pairs and steps, but 4 tasks.
- **BL1–BL3** (8324–8326): boolean only, **7 epochs** (~236×7/16 ≈ 104 steps) = X's steps, 1 task (repeated data).
- Eval: greedy PAL on held halves of the 6 IN tasks + web_of_lies + navigate. Modal L4, sequential.
- Checks: dry run (NGPU=2) passes; analyze.py tested on woltransfer2 outputs renamed.

## Prediction (written before any run)
Metric: held-out greedy PAL accuracy, seed-level gains vs BASE (strict parser as saved), on web_of_lies (n=125).
- **Validity:** XS mean gain on counting ≥ +5; BL mean gain on boolean ≥ +5. An arm failing this is uninterpretable.
- **H1 (diversity at low steps carries it):** XS mean wol gain ≥ **+6** and ≥2/3 XS seeds > 0. Predicted ~35%.
- **H2 (steps on one task carry it):** BL mean wol gain ≥ **+6** and ≥2/3 BL seeds > 0. Predicted ~30%.
- Reading fixed in advance: H1 PASS + H2 FAIL → task diversity; H2 PASS + H1 FAIL → amount of training/optimisation;
  both PASS → either suffices; both FAIL → needs both (diversity × steps), or the transfer is fragile across gen seeds.
- Reported without criterion: tracking (X hurt it −10 in woltransfer2: does XS too?), navigate, cap hits, final margins.

## Runs
Queued Modal `run.py 85` (JOB_MIN 75) in #82. Expected ~65 min (woltransfer2 took 66), ≤$1.7.
