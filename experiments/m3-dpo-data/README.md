# m3-dpo-data: does more question data in ONE label-free round help, and does the 2-seed soup + mix7 reach M5?

**Why.** m3-dpo-iter (#51): a 2nd MIXR-DPO round (reference reset to R1m) did not compound (R2−R1m −4.5 / −0.4).
Across earlier runs, one round at 2000 q gave +1.9/+2.4 and at 3000 q +3.3/+2.9/+5.3/+4.6/+1.7/+3.5, suggesting more
questions per round may help while more rounds don't. m3-soup-anchor (#51): a weight soup of seeds beats the seed
mean by +1.7 at 1× inference. This job tests the data lever with the KL reference kept at BASE, uses soups, and runs
the mix7 vote on the best soup as a direct M5 check (≥83.2 on the full test at ≤1377 tok/q).

**Design.** One Modal L4 job (`run.py`, copy of m3-soup-anchor/run.py; recipe unchanged: Qwen2.5-1.5B-Instruct,
8 CoT + 5 PAL samples per train q at T=0.8 (+greedy), MIXR pairs (plurality ≥5 of 13 with both formats), ≤2 pairs/q,
E = min over MIXR/COT arms, LoRA r16, β 0.1, lr 5e-5, 1 epoch, RPO alpha 1). One generation over **all 7473** GSM8K
train q (shuffle seed 2029; first 3000 = the same q as m3-soup-anchor). Arms:
- L1, L2: MIXR on pairs from all 7473 q (cap 6000), train seeds 7071, 7072.
- S1, S2: MIXR on pairs from the first 3000 q only (`--q_lim 3000`), same seeds.
- SOUPL = exact mean of L1, L2 deltas; SOUPS = mean of S1, S2 (rank-32 deltas padded in a rank-64 LoRA).
- Greedy eval of BASE, SOUPL, SOUPS, L1, L2, S1, S2 on the full GSM8K test (n=1319).
- mix7 (2 CoT + 5 PAL at T=0.7, plurality, ties → earliest; gsm8k-mixvote2 rule) for SOUPL and BASE on the full test,
  if the time guard allows.
Each L arm takes ~2.5× the training steps of an S arm, so L vs S confounds data with steps; that is the practical
question (use all the questions you have), and steps-matched control is left for later if D1 passes.

## Prediction (written #51, before any run)
Points on the full GSM8K test; paired sign tests.
- **D1 (data, decisive):** mean(L1,L2) − mean(S1,S2) ≥ +1.0 AND SOUPL − SOUPS > 0. Predicted +1.0, P(pass) ≈ 45%.
- **D2:** SOUPL − BASE ≥ +5.0 with p < .01. Predicted +5.5, P ≈ 55%.
- **D3 (soup replication, 2 seeds):** SOUPS − mean(S1,S2) ≥ +0.5. Predicted +1.0, P ≈ 60%.
- **D4 (M5):** mix7(SOUPL) ≥ 83.2 at ≤ 1377 tok/q. Predicted ≈ 80.5, FAIL (P ≈ 15%).
- **D5:** mix7(SOUPL) − mix7(BASE) ≥ +2.0 with p < .05. Predicted +2.0, P ≈ 45%.
- Validity: BASE greedy 68–72; L arms ≥ 3500 pairs; parsed ≥ 99%; PAL exec rate ≥ 85% in mix7.
If mix7 is skipped by the time guard, D4/D5 are "not run", not fails.
Reading: D1 PASS → question volume per round is the lever; next, add unlabeled GSM-style questions from other
sources (label-free training needs no answers). D1 FAIL → one round saturates near +3–5; M5 must come from a
teacher (m3-dpo-label) or inference.

## Run
Queued on Modal: `experiments/m3-dpo-data/run.py 270` (est. ~200 min: smoke 12, gen 60, L 2×35, S 2×14, eval 10, mix 15).
CPU smoke (0.5B, HF backend, tiny sizes) of each phase, #51. **Back →** `python experiments/m3-dpo-data/analyze.py`.

## Results (Modal L4, 236 min, ~$4.64; analysed #52) — confirmatory
Full GSM8K test, n=1319, greedy, max_new 512. Validity: BASE 69.98 PASS; parsed 100%; L arms 4573 pairs (≥3500) PASS;
S arms 1801 pairs; mix7 PAL exec: BASE 90.5%, **SOUPL 80.4% (FAIL, <85%)**.

| arm | greedy | − BASE (fixed/broken, p) | hits 512-token cap | train steps | final log-ratio margin |
|---|---|---|---|---|---|
| BASE | 69.98 | — | 15 | — | — |
| S1 / S2 | 72.33 / 73.46 | +2.35 (p=.06) / +3.49 (p=.003) | — | 113 | 3.6 / 1.9 |
| SOUPS | 74.37 | +4.40 (156/98, 3e-4) | 13 | — | — |
| L1 / L2 | 62.02 / 61.64 | −7.96 / −8.34 (both p<1e-7) | 461 (L1) | 286 | 14.8 / 13.2 |
| SOUPL | 61.79 | −8.19 (115/223, 4e-9) | 456 | — | — |

- **D1 FAIL:** mean(L) − mean(S) = −11.07; SOUPL − SOUPS = −12.59 (75/241, p=2e-21). Predicted +1.0.
- **D2 FAIL:** SOUPL − BASE −8.19. **D3 PASS:** SOUPS − mean(S) +1.48 (predicted +1.0).
- **D4 FAIL:** mix7(SOUPL) 75.59 at 1528 tok/q (needs ≥83.2 at ≤1377). **D5 FAIL:** mix7(SOUPL) − mix7(BASE) −1.44 (89/108, p=0.2).
  (D4/D5 are also compromised by SOUPL's 80.4% exec rate.) mix7(BASE) 77.03 (replicates m3-dpo-label's 77.33).

**Diagnosis (exploratory, from saved tails).** The L arms collapsed into verbose self-revision: 35% of answers (461/1319)
hit the 512-token cap vs 1% for BASE/SOUPS, with rambling like "However, we can directly use… The correct approach is…".
On items where L1 did *not* hit the cap it scored 87.4% vs S1's 84.4% on the same items (selected, easier items, so
not a fair gain). The collapse comes with a 4–8× larger final DPO log-ratio margin (13–15 vs 2–3.6) after 2.5× the
steps at the same lr — the over-optimisation signature also seen in m3-dpo-iter round 2 (whose failure, however, was
*not* truncation: its round-2 outputs stayed normal length). Data and steps are confounded (pre-stated), so this
does **not** show that more questions hurt; it shows that the unchanged recipe (lr 5e-5, β 0.1, 1 epoch, linear decay)
over-optimises at ~286 steps. Soup does not rescue collapsed seeds (SOUPL − L1/L2: −0.23/+0.15).
Weak seed in m3-soup-anchor (M2, 71.42) also had 3× more cap hits (52 vs 12–15): verbosity is the main failure mode
of this recipe. Next: a steps-matched or lower-lr/higher-β L arm, with a length check, before concluding on data volume.

**Soup vs each ingredient (answers review 2026-11-29; exploratory paired tests).**
SOUP(soup-anchor) − M1/M2/M3: +0.38 (p=.74) / +3.26 (p=.001) / +1.44 (p=.16). SOUPS − S1/S2: +2.05 (p=.03) / +0.91 (p=.36).
SOUPL − L1/L2: −0.23 / +0.15. So in both healthy soups the soup is ≥ every ingredient as a point estimate and clearly
beats the weakest, but is not significantly better than the best. Correct reading: **soup ≈ best seed at 1× inference,
i.e. insurance against a bad seed draw, not a gain over a good seed.** It stays the default for that reason only.
