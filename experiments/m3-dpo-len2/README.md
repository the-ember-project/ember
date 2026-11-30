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
