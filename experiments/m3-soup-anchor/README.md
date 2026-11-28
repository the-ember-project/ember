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
