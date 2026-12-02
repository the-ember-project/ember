# m3-dpo-sampo2: SamPO vs plain DPO at the standard 3000-question recipe, paired on two fresh samples (Kaggle)

**Why.** Companion to m3-dpo-sampo (Modal, full data). In m3-dpo-len2 the SamPO arm (+3.56, p=.003) and the plain arm
(+1.21, n.s.) came from *different* generation samples and train seeds, so SamPO − plain was not paired. Here each
pipeline trains both losses on the same generation sample with the same train seed, at the standard recipe
(first 3000 train q, cap 2000 pairs, lr 5e-5, β 0.1, α 1 NLL, LoRA r16, reference = BASE).

**Design.** `lab.py` runs two pipelines, one per T4, code = m3-dpo-sampo/run.py (copied).
- A (GPU0): gen seed 5053 → P2 (plain DPO, train seed 7103) → SP2 (SamPO, 7103) → eval BASE_A, P2, SP2.
- B (GPU1): gen seed 5054 → P3 (plain DPO, 7104) → SP3 (SamPO, 7104) → eval BASE_B, P3, SP3.
Greedy on the full GSM8K test (n=1319, max_new 512), per-item token counts.

## Prediction (written #54, before any run)
Paired exact sign tests; cap hits = answers ≥510 tokens.
- **V:** both BASEs 68–72; parsed ≥99%; each arm ≥1200 pairs.
- **K1 (SamPO vs plain, primary):** mean over pipelines of (SP − P) ≥ +1.0 and neither pipeline < 0. Predicted +1.5 (P ≈ 40%).
- **K2 (gain):** SP2 and SP3 each − own BASE ≥ +2.0 with p < .05. Predicted PASS (P ≈ 55%).
- **K3 (drift):** SP2 + SP3 cap hits ≤ P2 + P3 cap hits. Predicted PASS (P ≈ 60%).
- Exploratory: pooled with m3-dpo-len2 (SP1 +3.56, P1 +1.21): mean SamPO vs plain gain over 3 draws each; margins.

## Run
`lab.py 185` on Kaggle (expected ~160 min, as m3-dpo-len2). **Back →** `python experiments/m3-dpo-sampo2/analyze.py`.

## Results (Kaggle, 165 min; confirmatory)
3000 q, two fresh gen samples (A, B), same pairs/seed per SamPO-vs-plain pair; full test n=1319.
| arm | acc | vs BASE | cap hits | final margin |
|---|---|---|---|---|
| P2 (plain, sample A) | 74.91 | +5.23 (p=3e-5) | 40 | 4.69 |
| SP2 (SamPO, A) | 74.37 | +4.70 (p=1e-4) | 40 | 3.66 |
| P3 (plain, sample B) | 64.82 | −4.70 (p=8e-4) | 287 | 8.30 |
| SP3 (SamPO, B) | 68.69 | −0.83 (p=.56) | 113 | 4.14 |
- SP2 − P2 = −0.53 (p=.62); SP3 − P3 = +3.87 (p=5e-4).
- **K1 FAIL** (mean +1.67 but SP2−P2 < 0). **K2 FAIL** (SP3 −0.83). **K3 PASS** (153 ≤ 327 cap hits).
- Reading: SamPO slows verbosity drift (fewer cap hits, lower margin) but does not prevent it; on draw B both drifted.
  Plain DPO at 3000 q drifted in 1 of 2 draws (P3 margin 8.3, matching the "margin > ~8 = danger" rule). Combined
  with m3-dpo-sampo (full data: SamPO collapses), SamPO is dropped; label-free checkpoint stopping (m3-dpo-ckpt) is the fix.
