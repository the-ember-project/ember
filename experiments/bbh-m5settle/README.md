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
