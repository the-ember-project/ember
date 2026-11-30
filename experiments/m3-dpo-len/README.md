# m3-dpo-len: do length-safe preference pairs stop the verbosity drift of label-free DPO?

**Why.** Across 15 trained MIXR-DPO arms (m3-soup-anchor, m3-dpo-data, m3-dpo-reg), the gain over BASE falls with the
number of test answers that run into the 512-token cap (Spearman ρ = −0.83, p=1e-4; fit gain ≈ +3.8 − 0.036 × cap hits).
Capped answers are self-revision loops. Drift hits the full-data setting hard (m3-dpo-data L: 461 cap hits, −8) and
even the standard 3000-q recipe in some draws (m3-dpo-reg S1: 198 cap hits, −3.6). Length exploitation in DPO on
self-generated responses is well documented (Park et al. 2403.19159 R-DPO; AIPO 2409.08845; SamPO 2406.10957;
iLR-DPO 2406.11817), and "shortest correct sample as chosen" is a common data-side fix (e.g. 2502.20122 concise
self-training). New here: whether the cheap data-side fix makes label-free CoT+PAL-vote DPO at 1.5B *stable at full
data*, which would unlock data scaling (M5) and further rounds (M6).

**Design.** One Modal L4 job; recipe = m3-dpo-reg (Qwen2.5-1.5B-Instruct; new generation over all 7473 train q:
greedy + 7 CoT, greedy + 4 PAL at T=0.8, max_new 512; MIXR label = plurality ≥5 of 13 with both formats; LoRA r16,
β 0.1, α 1 NLL, 1 epoch, lr 5e-5, reference = BASE). All 7473 q, all pairs up to the common E (min over pair builders).
- **P (PLAIN, control):** m3-dpo-data pairs: random distinct label-matching sample vs random non-matching, ≤2/q.
- **N (LEN):** chosen = the shortest *finished* (<500 tokens re-tokenised; max_new 512) label-matching samples (≤2/q); each paired with a random
  non-matching sample that is at least as long. Both arms subsampled to the same E.
- Arms: N1 (seed 7091), P1 (7091), N2 (7092), SOUPN (exact LoRA mean of N1, N2), NS (LEN, first 3000 q, seed 7093,
  exploratory). Greedy eval on the full GSM8K test (n=1319, max_new 512) with per-item token counts.
- Pair length profiles (mean chosen/rejected tokens, truncation and chosen-longer rates) are saved in train_stats.

## Prediction (written #53, before any run)
Paired exact sign tests on the full test; cap hits = answers with ≥510 generated tokens.
- **V (validity):** BASE 68–72; parsed ≥99%; E ≥ 3000.
- **C (control drifts):** P1 has ≥100 cap hits. Predicted yes (P ≈ 70%). If C fails, L3 is uninformative.
- **L1 (no drift, primary):** both N seeds have ≤30 cap hits and mean tokens/answer ≤ 1.10 × BASE's. Predicted PASS (P ≈ 60%).
- **L2 (gain):** each N seed − BASE ≥ +2.0 with p < .05. Predicted PASS (P ≈ 55%).
- **L3 (fix vs control):** mean(N) − P1 ≥ +2.0. Predicted +4 (P ≈ 60%).
- **L4 (data now helps):** mean(N) − BASE ≥ +4.5 (above the S-recipe's typical +3.6). Predicted +3.5, FAIL (P ≈ 30%).
- **L5 (soup):** SOUPN ≥ best N seed − 0.5.
- Exploratory: NS vs N (3000 q vs 7473 q under LEN); pair length profiles of P vs N; final log-ratio margins.
Reading: L1+L2 PASS → adopt LEN pairs as the default; retry M6 (round 2, BASE reference) and data scaling with LEN.
L1 FAIL → the drift is not driven by pair length; try a loss-side fix (length-normalised / SamPO) next.

## Run
`run.py 255` on Modal. CPU smoke (0.5B, HF backend, tiny sizes) before queuing. **Back →** `python experiments/m3-dpo-len/analyze.py`.
