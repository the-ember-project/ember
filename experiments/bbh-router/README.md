# bbh-router: label-free per-task routing (trained PAL vs CoT vote) vs Qwen2.5-3B CoT greedy, on fresh halves

Confirmatory test of the exploratory rule in `../bbh-router-expl/` (58.2 macro vs 3B 59.1 on seen items, 4.2× tokens).
Question for M5-BBH: can Qwen2.5-1.5B + label-free training + a label-free routing rule come within 2 points of
Qwen2.5-3B CoT greedy on 22 BBH tasks at ≤5× tokens?

## Design
- **Items:** the 22 tasks' bbh-hybrid *held* halves (≤125/task, 2662 items; = idx[h:] of the Random(1234) shuffle).
  Never used to evaluate a 22-task-trained model or 3B. (I have seen 1.5B base CoT maj@10 and IN6-hybrid per-task results
  on them in bbh-hybrid; mild exposure, noted.)
- **Training (Kaggle, `run.py`):** exact copy of bbh-match3b job B (label-free multi-task PAL DPO, global cap 960 pairs,
  same hyperparameters) except: split un-swapped (train on the swap eval halves, label-free; eval on the halves above) and
  fresh seeds (gen 9711, train H1 9721 / H2 9722). PAL greedy eval arms BASE, H1, H2.
- **3B reference (Modal, `../bbh-router-3b/run3b.py`):** Qwen2.5-3B-Instruct CoT greedy (S3G) on the same items, seed 9731,
  same prompt/parser as bbh-match3b job A. Separate folder so the two GPU jobs never share a gpu-output/.
- **1.5B CoT samples:** existing bbh-hybrid `eval_COTV.s0/s1` (base 1.5B, 10 samples t>0, same items).
- **Router (fixed in bbh-router-expl, no labels):** per task, agreeCoT = item-mean probability that two distinct CoT samples
  (of 10) give the same parsed answer; agreePAL = fraction of items where H1 and H2 PAL greedy give the same parsed answer.
  Route PAL (HG2_22: that seed's PAL greedy + CoT sample 1, PAL weight 2, = bbh-match3b vote) if agreePAL > agreeCoT, else
  CV10 (CoT maj@10). Accuracy = mean over seeds H1, H2. Tokens counted as in bbh-router-expl (routing probe not counted;
  also reported with the probe).

## Prediction
Written before any output of these jobs exists.
- **R1 (primary, M5-BBH):** router ALL22 macro − S3G macro ≥ −2.0 and router tokens/item ≤ 5× S3G tokens/item.
- **R2:** router macro ≥ max(HG2_22 macro, CV10 macro) + 1.0 (routing adds value over either fixed method).
- **R3:** router picks the better (seed-mean) of HG2_22 vs CV10 on ≥ 16 of 22 tasks (ties count as correct).
- **Validity:** each training arm ≥300 pairs and final log-ratio margin < 25; S3G unparsed ≤ 25%; H1/H2 PAL unparsed ≤ 40%.
  If invalid, report as invalid, not as fail.
- Pooled exact sign test router vs S3G per seed reported (descriptive; R1 is the decision).
- Expected: S3G 57–61, router 56–59, CV10 ~48, HG2_22 ~55. P(R1 pass) ≈ 0.5, P(R2) ≈ 0.6, P(R3) ≈ 0.75.
- Decision: R1 PASS → M5-BBH met at this bar (note: it needs two trained adapters to route); R1 FAIL → close M5-BBH as
  "needs scale or a new lever"; record per-task gaps.

`analyze.py` written and tested on fake data in #97, before any job output (fake check only: the fake run failed the token criterion as built).
