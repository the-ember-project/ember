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
