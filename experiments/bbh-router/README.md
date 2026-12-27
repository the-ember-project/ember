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

## Results (#98, confirmatory; analysed with the pre-registered analyze.py → results.txt)
Validity: H1/H2 960 pairs each, final margins 12.4 / 14.2 (<25); PAL unparsed 25.4% / 26.0% (≤40); 3B S3G unparsed 0.3%. VALID.
Macro (22 tasks, bbh-hybrid held halves, n=2662): 3B CoT greedy S3G **59.8**; 1.5B CoT maj@10 47.4; trained hybrid HG2_22
55.1 / 56.2; **router 57.7 / 58.5 (mean 58.1)**. Tokens/item: router 1105 = 4.22× S3G (4.68× counting the second-adapter probe).
- **R1 PASS** (marginal): router − S3G = −1.7 (bar ≥ −2.0), tokens 4.22× (≤5). Per seed −2.1 (H1, would fail alone) and −1.3 (H2).
- **R2 PASS:** router − best fixed method (HG2_22 55.6) = +2.5 (bar +1.0).
- **R3 PASS:** right pick on 18/22 tasks (misses: boolean, temporal, LD7, geometric — all small differences except temporal).
- Pooled sign tests vs S3G (descriptive): H1 fixed 437 / broken 492, p=.076; H2 443 / 474, p=.32.
- Exploratory (boot.py, added after seeing R1–R3): stratified bootstrap 95% CI of router − S3G = [−3.7, +0.3] (seed mean);
  P(gap ≥ −2) ≈ 0.63. So the pass is at the point estimate; non-inferiority at −2 is **not** statistically established.
- Per task: router beats 3B by +19..+40 on tracking ×3, +15 multistep, +6 hyperbaton, +7 ruin_names; loses −8..−26 on
  LD5/LD7, salient, date, temporal, disambiguation, snarks, web_of_lies (the CoT-routed language/logic tasks).
Caveats: routing needs two independently trained adapters plus base model and a Python interpreter; HG2's PAL-wins-ties weight
was chosen in exploratory analysis on these held halves (bbh-hybrid); router rule was devised on the other halves (#97).
Decision (pre-registered): M5-BBH met at this bar, marginally. The remaining gap sits on tasks where 1.5B's own vote is far below
3B, which own-vote training cannot fix.

### Exploratory follow-ups (#98, same items, after R1–R3; scripts perq.py → perq.txt, probek.py → probek.txt, boot.py → boot.txt)
- Per-question routing, no task labels: C "PAL greedy if it parses, else CoT maj@10" 56.5 / 57.2 (−3.3/−2.6 vs 3B) at only
  2.75× tokens; A "both adapters agree → PAL, else CoT maj@10" 57.6 at 5.5×; B "PAL == CoT sample 1 → it, else maj@10" 48.7
  (bad: on PAL-strong tasks CoT rarely agrees). D per-task route + maj@10 fallback when PAL abstains 58.2 / 58.6 (+0.3 over R).
- Probe size: routing from k random unlabeled items per task gives macro 56.5 (k=5), 57.2 (10), 57.7 (20), 58.0 (40) vs 58.1 with
  all ~121; same route as full on 18.6 / 19.7 / 20.9 / 21.6 of 22 tasks. ~20–40 unlabeled items per task fix the route, so the
  router is a cheap per-task memory of "which method works here".

## Review response (#106, weekly review 2026-12-27) — R1 token half relabelled
The review is right: the 4.22× token figure counts only the method each task is routed to, not the routing signal. Computing the
routing rule as it was run needs CoT ×10 on every item (agreeCoT) and both adapters on every item (agreePAL). Recomputed
(exploratory, same files): full procedure **2146 tokens/item = 8.19× S3G**, which fails R1's ≤5× bar. R1 is therefore
**FAIL as executed** (accuracy half passed marginally: −1.7, CI [−3.7, +0.3]). The cheap variant (route from k probe items per
task) is exploratory only (k=20: −2.1; k=40: −1.8). M5-BBH is **not met**; settling it needs a fresh run that sets the route on
a separate unlabelled probe set and counts the probe tokens.
