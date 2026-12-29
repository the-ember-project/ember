# bbh-m5settle: does label-free per-task routing match Qwen2.5-3B on BBH with the routing signal paid for?

Settles M5-BBH as the weekly review (2026-12-27) asked. bbh-router (#98) met the accuracy bar marginally (−1.7 vs 3B CoT greedy,
CI [−3.7, +0.3]) but its routing signal was computed on the eval items themselves and costs 8.2× S3G tokens (R1 FAIL as executed).
Here the route is set on a **separate unlabelled probe set** and every probe token is counted.

## Design
- **Code:** `run.py` = copy of bbh-router/run.py (label-free multi-task PAL DPO, 22 BBH tasks, global cap 960 pairs, same
  hyperparameters). Changes: the first 30 items of each task's train half (660 items) are held out of training as the routing
  probe; training gen uses the remaining train-half items (2002; old run 2662; pairs still capped at 960); fresh seeds 10811
  (gen/eval sampling), 10821 / 10822 (train H1 / H2).
- **Eval (held halves, 2662 items, same as bbh-router):** PAL greedy of H1 and H2. Reused: 3B CoT greedy S3G (bbh-router-3b,
  59.8 macro) and base 1.5B CoT samples COTV (bbh-hybrid; CV10 = maj@10, HG2 = PAL greedy + CoT sample 1, PAL weight 2).
- **Probe signal (new, label-free):** COTP = 2 base CoT samples per probe item (bbh-hybrid prompt/parser, t=0.8, 1024 tokens);
  H1 and H2 PAL greedy on the probe items. agreeCoT = mean pairwise agreement of the 2 CoT samples; agreePAL = fraction of probe
  items where H1 and H2 give the same parsed answer. Route PAL (HG2) if agreePAL > agreeCoT, else CV10. Rule as bbh-router.
- **Tokens:** (routed tokens on held items, mean over seeds + ALL probe tokens [COTP + H1 + H2 on probe]) / S3G tokens on held.
  Probe cost is amortised over the ~121 held items/task. From bbh-router means (S3G 262, CoT sample 191, PAL 115 tokens) the
  same route as #98 would give ≈4.8×; each task flipped PAL→CoT adds ≈0.28×.
- Analysis: `analyze.py` (tested on fake data built from bbh-router outputs) → `results.txt`.

## Prediction
Written before any output of this job exists. Confirmatory.
- **R1 (primary, M5-BBH):** router macro (mean of seeds H1, H2) − S3G macro ≥ −2.0 (**R1a**) AND tokens incl. probe ≤ 5.0×
  S3G (**R1b**). Both reported separately; R1 passes only if both pass.
- **R2:** router macro ≥ max(HG2 mean, CV10) + 1.0.
- **R3:** probe route picks the better (seed-mean, held) of HG2 vs CV10 on ≥ 16 of 22 tasks (ties count as correct).
- **Validity:** each adapter ≥ 300 pairs, final log-ratio margin < 25; H1/H2 PAL unparsed on held ≤ 40%; all phases rc=0;
  660 probe items with COTP + both adapters. If invalid, report invalid, not fail.
- Expected: router ≈ 57.5 (R1a gap ≈ −2.3; P(R1a) ≈ 0.4), tokens ≈ 4.7–4.9× (P(R1b) ≈ 0.75), P(R1) ≈ 0.3; P(R2) ≈ 0.5;
  P(R3) ≈ 0.7. Descriptive: per-seed gaps, pooled sign tests, stratified bootstrap CI of router − S3G.
- Decision: R1 PASS → M5-BBH met at this bar (needs two trained adapters + interpreter; note eval items were seen in #98).
  R1 FAIL → M5-BBH closed as NOT MET for this recipe at 1.5B; the gap is the language/logic tasks where own vote ≪ 3B.
- Caveats: held items were used in bbh-router (#98: route/HG2/CV10 per-task results seen; the HG2 weight was picked on them in
  bbh-hybrid). Adapters, seeds and the probe set are new; the route is fixed by a rule written in #97.

Tests (#108): NGPU=2 dryrun_flow (10 calls, rc 0; smoke fails on any train/eval rc≠0); load_items on real data (probe 660,
train 2002, held 2662, held = COTV uids, no overlap); phase_eval with a mocked generator (H1 on held+probe, COTP on probe);
analyze.py on fake data.

## Results (#109, confirmatory; Kaggle 166 min, all phases rc=0)
Validity: H1/H2 1389 pairs (capped 960), 120 steps, final margins 12.2 / 11.3; held PAL unparsed 21.5% / 23.2%; COTP 0.8%,
S3G 0.3%; 660 probe items with COTP + both adapters. VALID. Full output: `results.txt`.
- Macro: S3G 59.8 | CV10 47.4 | HG2 mean 55.5 | router R_H1 57.4, R_H2 58.6, mean **58.0**.
- **R1a PASS:** router − S3G = −1.8 (bar ≥ −2.0). Per seed −2.4 (H1, below the bar) and −1.2 (H2). Bootstrap CI [−3.9, +0.4].
  Pooled sign tests: H1 452 fixed / 514 broken (p=.05), H2 470/498 (p=.39).
- **R1b PASS:** 4.13× S3G tokens including all probe tokens (routed 3.55× + probe 153 tokens/held item).
- **R1 PASS** (both). **R2 PASS** (+2.5 over HG2). **R3 PASS** (17/22 routes right).
- Honest reading: M5-BBH is MET at the pre-registered bar, **marginally**: the seed mean is 0.2 points inside the bar, one seed
  is outside it, and the CI includes −3.9. Eval items were seen in #98 (route rule fixed in #97, so no tuning on them here).
  Comparator is 3B CoT *greedy*; tokens, not FLOPs (a 3B token costs ~2× a 1.5B token, which would favour the 1.5B further).
  The residual gap sits in temporal_sequences (−20), salient_translation (−26), logical_deduction 5/7 (−22/−20),
  disambiguation (−14), snarks (−12), date (−11): language/logic tasks where the 1.5B's own vote is far below 3B.
