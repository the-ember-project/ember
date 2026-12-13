# bbh-gated — one label-free multi-task model on the BBH tasks where single-task training works

## Why
Single-task label-free PAL DPO (Qwen2.5-1.5B-Instruct) raised held-out greedy on 6 BBH tasks: tracking_5 +43.2, tracking_7 +68.0
(bbh-paltrain/votegap), object_counting (neutral prompt N) +12.8 (mean of palcount +14.8, colorfix +10.8), colored_objects +6.0
(colorfix), boolean +8.8, multistep +6.4 (bbh-votepred #77); mean **+24.2**. But the one multi-task attempt (bbh-paltransfer,
10 tasks incl. 7 where training does nothing) kept only 49%/81% of the tracking gain and lost −2.5 on the other tasks.
Question: if training is restricted to tasks where it works (IN), does **one** model keep most of the single-task gains, and does
it leave untrained tasks (OUT) alone? That decides whether label-free self-training can build a multi-skill model, not just
per-task specialists. The gate here is from earlier experiments' results (not a label-free rule) — stated as such.

## Design
- IN (train halves used, unlabelled): tracking_shuffled_objects_five/seven, object_counting (prompt N), reasoning_about_colored_objects,
  boolean_expressions, multistep_arithmetic_two. OUT (never trained): navigate, web_of_lies, logical_deduction_three_objects,
  date_understanding, temporal_sequences, penguins_in_a_table (73 held items). Halves: Random(1234) shuffle, as in all bbh-* runs.
- gen (fresh seed 7711): greedy + 11 PAL samples at T=0.8 per IN train item; label = plurality if ≥6/12 agree; pairs as bbh-votepred
  (chosen = program giving the label, rejected = executing program giving another answer, ≤4/q). Same DPO+NLL recipe (β .1, α 1,
  LoRA r16, lr 5e-5, 2 epochs, effective batch 16), all IN pairs mixed. Arms G1/G2 (train seeds 7721/7722, one per T4).
- Eval on held-out halves only: BASE, G1, G2 greedy PAL on all 12 tasks; VOTE = BASE maj@12 (T=0.8) on IN held.

## Prediction
Metric: held-out greedy PAL accuracy, strict parser as saved, exact sign test on paired items vs BASE.
- **H1 (retention):** for each of G1, G2, pooled IN (n=750) G − BASE ≥ **+18.0** (75% of the single-task mean +24.2) with p<.05.
  Predicted: point ≈ +17 (range +10 to +24); both seeds pass ~35% → **predicted FAIL**.
- **H2 (non-tracking IN, n=500):** for each seed, G − BASE ≥ +5 with p<.05 (single-task mean +8.5). Predicted PASS (~60%), point +6.
- **H3 (no harm on OUT, n=698):** for each seed, G − BASE ≥ −2.0. Predicted point −1.5; ~50%, call it PASS narrowly.
- **H4 (own-vote rule, non-tracking IN, n=500):** |mean(G1,G2) − VOTE| ≤ 4. Predicted PASS (~65%).
- Reported, no criterion: per-task tables vs the single-task references above (exploratory: different seeds/samples), unmatched%
  and cap hits (ntok ≥510) per group, label coverage/precision per task, steps and final log-ratio margin.
- Validity: an arm with cap hits > BASE + 5 points on IN or OUT is flagged and H1–H4 reported with and without it. BASE tracking_5
  held should be 35–55 (earlier 44.8).

## Runs
CPU smoke then Kaggle `run.py 150` (in-job guard JOB_MIN=135; in-job smoke on 2 items/task first).
CPU smoke (#77; 0.5B, HF, counting/boolean/penguins): gen (IN only), train G1/G2, eval BASE/G1/G2 rc=0; VOTE eval still running at queue time (code path unchanged except IN filter; in-job smoke also covers it). Queued Kaggle run.py 150.

## Results (Kaggle run 2026-12-13, 87 min; analysed session #78; `analysis.txt`) — confirmatory
Both arms valid (cap hits ≤0.4% IN, 1.3–1.4% OUT vs BASE 7.2%; no flag). 987 pairs, 124 steps, final margin 16.1/16.9.
Label coverage on train halves: tracking_5/7 only .14 (95 of 987 pairs), counting .82, colored .59, boolean .92, multistep .94.

| group | BASE | VOTE | G1 | G2 |
|---|---|---|---|---|
| IN (n=750) | 58.5 | 74.4 | 67.2 (+8.7, 145/80, p=2e-5) | 75.6 (+17.1, 172/44, p=4e-19) |
| IN non-tracking (n=500) | 70.2 | 81.4 | 77.4 (+7.2, p=.002) | 81.4 (+11.2, p=6e-8) |
| OUT (n=698) | 36.4 | – | 38.3 (+1.9, p=.34) | 39.8 (+3.4, p=.06) |

- **H1 FAIL** (both seeds; +8.7 and +17.1 < +18; predicted FAIL).
- **H2 PASS** (+7.2, +11.2; both p<.05).
- **H3 PASS** (OUT +1.9, +3.4 ≥ −2; no harm, in fact slightly positive).
- **H4 PASS** (non-tracking mean 79.4 vs own vote 81.4, −2.0).

Per task (mean G − BASE vs single-task reference): counting +12.8 (12.8), colored +8.4 (6.0), boolean +9.6 (8.8), multistep +6.0 (6.4)
→ the non-tracking single-task gains are kept in full. Tracking_5 +10.8 (ref 43.2), tracking_7 +29.6 (ref 68.0), with a large seed split
(G1 51.2/42.4 vs G2 60.0/68.0). So the H1 shortfall is entirely tracking.

Caveats (from the 12-13 review, agreed): (1) IN tasks were chosen on the same held-out halves → regression to the mean biases H1/H2 down;
(2) the tracking reference comes from bbh-paltrain (3 tracking tasks jointly, ~88 labelled q vs 35 here); (3) tracking had only 35
labelled questions / 95 pairs — data starvation is a simpler explanation than multi-task interference; (4) margin 16–17 is high
(single-task 4.5–10), possible over-optimisation. Not tested here which of (3)/(4) matters → bbh-gated2.

Exploratory (not pre-registered): web_of_lies (OUT, never trained) rose 46.4 → 59.2 in BOTH seeds (37/21, p=.048 each, 3 of the
fixes from BASE-unmatched outputs); trained programs compute truth by chained assignments instead of nested ifs. 1 of 6 OUT tasks at
p≈.05 per seed is a multiple-comparison candidate, not a finding → replication pre-registered in bbh-gated2. navigate (OUT) +0.8.
