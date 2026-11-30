# m3-dpo-len2: length-safe pairs and SamPO at the standard 3000-question recipe (Kaggle, 2 T4s)

**Why.** Companion to m3-dpo-len (Modal, full 7473-q data). Verbosity drift (self-revision loops into the 512-token
cap) also hit the standard 3000-q MIXR-DPO recipe in m3-dpo-reg (S1: 198 cap hits, −3.6; S2: 119, −0.7), and gain vs
cap hits correlates at ρ = −0.83 across 15 arms. This job tests the data-side fix (LEN pairs, see m3-dpo-len) at the
standard recipe on two fresh generation samples, and one loss-side fix: **SamPO** (Lu et al. 2406.10957), which
down-samples the per-token log-ratios of the longer response to the shorter one's length so the DPO margin carries no
length signal (no new hyperparameter).

**Design.** `lab.py` runs two independent pipelines, one per T4, each with its own generation over the first 3000 GSM8K
train q in the usual order (greedy + 7 CoT, greedy + 4 PAL at T=0.8; vLLM seeds 5051 / 5052). Recipe as m3-dpo-reg
(LoRA r16, β 0.1, α 1 NLL, lr 5e-5, 1 epoch, reference = BASE, E = common pair count over PLAIN/COT/LEN builders).
- Pipeline A: **N1** (LEN pairs, DPO, seed 7094), **P1** (PLAIN pairs, DPO, seed 7094); eval BASE_A, N1, P1.
- Pipeline B: **N2** (LEN pairs, DPO, seed 7095), **SP1** (PLAIN pairs, SamPO, seed 7095); eval BASE_B, N2, SP1.
Greedy on the full GSM8K test (n=1319, max_new 512), per-item token counts. Each arm is compared with its own pipeline's BASE.

## Prediction (written #53, before any run)
Paired exact sign tests; cap hits = answers ≥510 tokens.
- **V:** both BASEs 68–72; parsed ≥99%; E ≥ 1200 in both pipelines.
- **K1 (no drift):** N1 and N2 each ≤30 cap hits. Predicted PASS (P ≈ 65%).
- **K2 (gain):** mean(N − own BASE) ≥ +3.0 and each N p < .05. Predicted +3.5 (P ≈ 50%).
- **K3 (LEN vs PLAIN, same sample):** N1 − P1 ≥ +1.0. Predicted +1.5 (P ≈ 45%; depends on whether P1 drifts).
- **K4 (SamPO):** SP1 ≤30 cap hits and SP1 − BASE_B ≥ +2.0 with p < .05. Predicted PASS (P ≈ 45%).
- Exploratory: N2 − SP1; pair length profiles (train_stats); final log-ratio margins; pooled with m3-dpo-len: do all
  LEN seeds stay ≤30 cap hits while PLAIN seeds vary?

## Run
`lab.py 200` on Kaggle (JOB_MIN 190 guard; expected ~160 min wall: install+smoke ~20, gen ~66, 2 × ~35 train, eval ~10).
**Back →** `python experiments/m3-dpo-len2/analyze.py`.

## Results (#54, confirmatory; Kaggle 161 min)
n=1319. BASE_A 69.60, BASE_B 69.45.
| arm | acc | Δ own BASE (fixed/broken, p) | cap hits | tok/ans | final margin |
|---|---|---|---|---|---|
| N1 (LEN, A) | 56.94 | −12.66 (101/268, 1e-18) | 1 | 125 | 29.7 |
| P1 (PLAIN, A) | 70.81 | +1.21 (139/123, 0.35) | 26 | 238 | 1.66 |
| N2 (LEN, B) | 59.59 | −9.86 (109/239, 3e-12) | 0 | 126 | 38.2 |
| SP1 (PLAIN + SamPO, B) | 73.01 | +3.56 (141/94, 0.003) | 36 | 241 | 1.66* |
- V PASS. **K1 PASS** (1, 0 cap hits). **K2 FAIL** (mean N−BASE −11.3). **K3 FAIL** (N1−P1 −13.9, p=3e-20).
  **K4 FAIL** on the cap-hit part only (36 > 30); the gain part passes (+3.56, p=.003). Exploratory N2−SP1 −13.4.
- *SP1's logged margin equals P1's to 4 digits (1.657); other logged fields differ, so likely a coincidence, but the SamPO
  margin is a sampled-token margin and not comparable.
- Reading: as in m3-dpo-len, LEN pairs teach brevity and cost 10–13 points at the standard recipe. SamPO gave the best
  gain of the four arms, but its comparison with P1 is unpaired (different generation sample and seed). Follow-ups:
  m3-dpo-sampo (Modal, full data) and m3-dpo-sampo2 (Kaggle, paired SamPO vs plain on two fresh samples).
