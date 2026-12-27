# bbh-hybrid-swap (#90): fresh-item confirmation of the cheap CoT + trained-PAL hybrid

## Why
bbh-hybrid-budget (#89, a re-analysis) found that the label-free PAL-trained model's greedy answer plus one CoT sample
(HG2) beats CoT maj@10 by +6.0 macro on 22 BBH tasks at 1/5.5 the tokens, and (exploratory) that the 4-generation hybrid
is held back by a tie rule (PAL weight 2 ties a CoT pair; ties went to CoT). Two weaknesses: it reused bbh-hybrid's data,
and the 6 trained (IN) tasks were *selected* on the same held halves that judged them (review 2026-12-13).

This run swaps the halves: the gated2 "G" recipe (label-free multi-task PAL DPO on 6 IN tasks) is trained on the old
held halves and everything is evaluated on the old *train* halves (verified: swapped held uids == bbh-hybrid train uids,
0 overlap with its held uids). This model never trains on them. **Correction (review 2026-12-20, added #92 before results):**
these items are *not* fully free of selection: bbh-bimodal's held half = this eval half, and bbh-votepred picked boolean and
multistep (2 of IN-6) from bimodal's held-half BASE greedy/vote numbers, and label-precision gates were computed there too.
The bias is weaker than selecting on trained gains. Mitigation: P4b (same quantity on IN-4, i.e. IN-6 without boolean and
multistep) is reported alongside P4 as a secondary line; and P5 (never-trained OUTNEW16) is the selection-free hybrid test. Fresh seeds everywhere (gen 9111, CoT 9112, eval 9113/9114, train 9121/9122). Same model (Qwen2.5-1.5B-Instruct),
prompts, parsers, k (CoT 10 samples T=0.8; PAL greedy + 2 samples per trained model) and training hyperparameters as bbh-hybrid.

Code: `run.py` = bbh-hybrid/run.py with the split swapped, seeds changed, CoT vote-only (gzipped), eval files gzipped/shortened,
and the vLLM check run at Gen's settings (abort instead of HF fallback, lesson from xfamily #87). Analysis: `analyze.py`
(arm definitions identical to bbh-hybrid-budget/budget.py and explore.py). Kaggle, `run.py 170`.

## Prediction (written 2026-12-19 before any run)
Metric: macro accuracy (mean of per-task %) on the swapped held halves; hybrid arms averaged over the 2 trained seeds
(seed values reported). Arms (votes: CoT answers weight 1, PAL answers weight w; None ignored; ties → first counted, i.e. CoT):
- CV4 / CV10: CoT maj@4 / maj@10 (first k samples).
- HG2: 1 CoT sample + trained-PAL greedy, w=2.
- HG4w2: 3 CoT + PAL greedy, w=2.  HG4w25: same with w=2.5.
- HG4p: 2 CoT + PAL greedy + 1 PAL sample, w=2.
- BASE / G: PAL greedy of the untrained / trained model.

| # | Criterion | Pass if | Predicted |
|---|---|---|---|
| P1 | HG2 − CV10, ALL22 | ≥ +3.0 | +5 |
| P2 | HG4p − CV10, ALL22 | ≥ +4.0 | +6 |
| P3 | HG4w25 − HG4w2, ALL22 (tie-rule fix) | ≥ +1.5 | +2 |
| P4 | G − BASE PAL greedy, IN6 (training gain on unselected items) | ≥ +10 | +18 |
| P5 | HG2 − CV10, OUTNEW16 (no loss on never-trained tasks) | ≥ −2.0 | −1 |

Also reported, not judged: tokens/item per arm, pooled sign tests (fixed/broken) for P1/P2 per seed, per-task deltas.
Validity (checked before reading P1–P5): ≥2600 items with all arms; CoT sample unparsed ≤25% overall; BASE PAL greedy
unparsed on IN ≤20%; trained runs' final log-ratio margin reported (>~25 = over-optimised, as in gated2 W).
Each criterion is reported as measured; no overall pass/fail.

Note (added #90 after testing analyze.py on bbh-hybrid's *old* data, before this run): there P4's quantity was +13.7
(seeds +18.7/+8.8; margins ~22), so my +18 predicted value is optimistic; the pass threshold (+10) is unchanged.
analyze.py reproduces budget.py/explore.py numbers exactly on the old data (P1 +6.0, HG4p +7.6, P3 +2.7, P5 −0.7).

## Results (Kaggle run 2026-12-20, 134 GPU min; analysed #93; **confirmatory**)
Validity OK: 2662 items, CoT unparsed 0.6%, BASE PAL unparsed on IN 9.6%; final log-ratio margins 18.5 / 21.6 (<25).

| # | Measured (mean; seeds) | Threshold | Verdict |
|---|---|---|---|
| P1 | HG2 − CV10 ALL22 = **+7.0** (+7.3/+6.6); pooled sign tests p=5e-10 / 1e-8 | ≥ +3 | PASS |
| P2 | HG4p − CV10 ALL22 = **+8.1** (+8.4/+7.8); p=7e-15 / 6e-13 | ≥ +4 | PASS |
| P3 | HG4w25 − HG4w2 = **+3.4** (+3.4/+3.3) | ≥ +1.5 | PASS |
| P4 | G − BASE PAL greedy IN6 = **+18.6** (+17.6/+19.6) | ≥ +10 | PASS |
| P4b | same, IN6 minus boolean/multistep = **+22.9** | ≥ +10 (secondary) | PASS |
| P5 | HG2 − CV10 OUTNEW16 = **−1.0** (+0.0/−1.9) | ≥ −2 | PASS |

Tokens/item: HG2 ~345 vs CV10 1907 (1/5.5). HG2 macro: IN6 81.5 vs CV10 53.3; OUTNEW16 45.5 vs 46.5.

Reading: on items that were not used to *train or pick by trained gain*, the cheap hybrid (trained-PAL greedy + 1 CoT)
beats CoT maj@10 by +7.0 at 1/5.5 the tokens, but, as on the old split, the whole gain sits on the 6 trained tasks
(IN6 +28); on the 16 never-trained tasks it ties (−1.0). P4b (+22.9 without the two tasks votepred picked on these items)
shows the training gain is not driven by that residual selection. BASE PAL unparsed on IN is only 9.6%, so parse fixes
cannot account for most of the +18.6. Honest headline: **label-free PAL training on a task + PAL-greedy/1-CoT hybrid gives a
large cheap gain on trained tasks and costs nothing (−1) on untrained ones**; the hybrid itself is not a gain on untrained
tasks. P3 confirms the tie-rule diagnosis from #89 (w=2.5 avoids CoT 3-way ties overruling PAL).


## Review note (2026-12-27, handled #107)
The provenance log has no prediction-change entry showing P4b was in the registered prediction, so **P4b (+22.9) is treated as
exploratory**. P1–P5 are unaffected.
