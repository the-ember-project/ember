# m3-soup-anchor: weight soup of label-free DPO seeds, and a self-anchor against breaks (first Modal job)

**Why.** m3-dpo-mech (#47) showed the MIXR-DPO GSM8K gain is net churn (+136 fixed / −85 broken per seed), the
seeds disagree on 200+ test items, and a plurality vote over 3 seeds' greedy answers (ENS3) scored 76.0 vs ~73.5 per
seed — but at 3× inference. Two cheap levers toward M5 (1.5B ≥ 83.2 on GSM8K test at ≤5× 3B tokens):
1. **SOUP**: average the 3 seeds' LoRA deltas into one adapter (1× inference). Model soups (Wortsman et al. 2022) report
   that averaging fine-tunes from one init keeps shared gains and cancels run-specific noise.
2. **ANCH**: MIXR-DPO plus a self-anchor: per-token NLL (λ=1) on the policy's *own greedy* CoT for train questions where
   all 8 CoT answers agree and ≥3 of 5 PAL agree (label-free). Aim: cut breaks on items the model already gets right.
   (The recipe already has RPO-style NLL on the *chosen* T=0.8 samples, alpha=1; the anchor is different data.)

**Design.** One Modal L4 job (`run.py`, copied from m3-dpo-rep/run.py; recipe unchanged: Qwen2.5-1.5B-Instruct, 3000
GSM8K-train q, 8 CoT + 5 PAL samples, MIXR pairs, cap 2000/E=min arm, LoRA r16, β 0.1, lr 5e-5, 1 epoch, fp16).
One generation (vLLM seed 4041) shared by all arms. Train seeds (pair sampling + order): M1 7071, M2 7072, M3 7073
(MIXR); A1 7071, A2 7072 (ANCH, matched to M1/M2 so pairs and order are identical; only the anchor term differs).
SOUP = exact mean of M1–M3 deltas as one rank-64 LoRA (concatenated A, B/3; checked in-job). Greedy eval on the full
GSM8K test set (n=1319) of BASE, SOUP, M1–M3 first; then A1, A2 only if the time guard allows (anchor arms are second
priority). Seeds 7071–7073 were never used before. `analyze.py` computes the verdicts from per-question files.

## Prediction (written before any run)
Accuracy in points on the full GSM8K test; paired sign tests vs the in-job BASE.
- **V0 (validity):** each M_i − BASE in [+1, +6.5] (earlier seeds +2.9…+5.3). If a seed falls outside, report it and
  read S1 with caution.
- **S1 (soup beats its parts):** SOUP − mean(M1,M2,M3) ≥ +1.0. Predicted +1.0 (P(pass) ≈ 50%). Caveat: the seeds share
  generation data, so their spread is smaller than across m3-dpo-rep's seeds and the soup has less noise to cancel.
- **S2:** SOUP ≥ best single M_i (≥ 0 points). Predicted pass, ~55%.
- **S3:** SOUP − BASE ≥ +4 with p < .01. Predicted +4.8, pass ~55%.
- **A1 (anchor cuts breaks):** mean broken(A_i vs BASE) ≤ 0.8 × mean broken(M_i vs BASE), i = 1, 2. Predicted pass ~55%
  (breaks −25%).
- **A2 (anchor raises net gain):** mean(A_i − BASE) − mean(M_i − BASE) ≥ +0.5, i = 1, 2. Predicted +0.3, FAIL (~40%).
- Exploratory: ENS3 (plurality of M1–M3 greedy answers, ties → M1) vs SOUP; anchor set size and precision; tokens/q.
If the anchor arms are skipped by the time guard, A1/A2 are "not run", not fails.

## Run
Queued on Modal: `experiments/m3-soup-anchor/run.py 295`. Smoke pass of every phase on a tiny slice inside the job,
then the full run. CPU smoke (0.5B, HF backend, tiny sizes, loosened thresholds via env) passed all phases, #50.
**Back →** `python experiments/m3-soup-anchor/analyze.py`.

## Results (Modal L4, 133 min, ~$2.62; analysed #51) — confirmatory
Full GSM8K test, n=1319, greedy. BASE 69.75.
| arm | acc | Δ vs BASE (fixed/broken, p) | tok/q |
|---|---|---|---|
| SOUP (mean of M1–M3, 1× inference) | **74.68** | +4.93 (137/72, p=8e-6) | 234 |
| M1 | 74.30 | +4.55 (142/82, p=7e-5) | 237 |
| M2 | 71.42 | +1.67 (139/117, p=0.19) | 261 |
| M3 | 73.24 | +3.49 (139/93, p=0.003) | 212 |
| A1 (anchor, matched M1) | 72.63 | +2.88 (114/76, p=0.007) | 220 |
| A2 (anchor, matched M2) | 71.87 | +2.12 (121/93, p=0.065) | 241 |
- V0 PASS (all three seeds in [+1, +6.5]).
- **S1 PASS**: SOUP − mean(M) = +1.69 (pred +1.0). SOUP vs M1 +0.38 (p=0.74), vs M2 +3.26 (p=0.001), vs M3 +1.44 (p=0.16).
- **S2 PASS** (SOUP ≥ best seed, by +0.38: a tie in practice). **S3 PASS** (+4.93, p=8e-6).
- A1 FAIL: anchor breaks 84.5 vs MIXR 99.5 (ratio 0.85; needed ≤0.8). A2 FAIL: net −0.61 (A1 −1.67, A2 +0.45).
  The anchor cuts breaks a little but cuts fixes more (114/121 vs 142/139): it damps the update overall.
- Exploratory: ENS3 (3× inference) 76.95 > SOUP 74.68. Anchor set 1179 q, label precision 0.992.
**Reading.** A weight soup of seeds removes the bad-seed risk (M2) at 1× inference cost: it matches the best seed
and beats the average by +1.7. It does not reach the 3-model ensemble (−2.3). Use SOUP as the default MIXR recipe
from now on (costs 3× training, which is cheap: 14 min/seed on an L4). Self-anchor: dropped.

## Review 2026-11-29 response (#52)
Agreed: "soup beats its parts" was overstated. Paired tests vs each ingredient: SOUP − M1/M2/M3 = +0.38 (p=.74) /
+3.26 (p=.001) / +1.44 (p=.16). Replications in m3-dpo-data: SOUPS − S1/S2 = +2.05 (p=.03) / +0.91 (p=.36); SOUPL
(two collapsed seeds) − L1/L2 = −0.23 / +0.15. Corrected reading: **soup ≈ the best seed at 1× inference** — it removes
the risk of a bad seed draw (M2 here, which also had 3× more 512-token truncations) but does not beat a good seed.
It stays the default for that reason. Closer precedent than Wortsman: WARP (Ramé et al. 2406.16768).
