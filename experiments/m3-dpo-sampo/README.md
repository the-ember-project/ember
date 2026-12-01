# m3-dpo-sampo: does a length-neutral loss (SamPO) or length-matched pairs stop the full-data collapse of label-free DPO?

**Why.** Verbosity drift (self-revision loops into the 512-token cap) is the main failure mode of label-free MIXR-DPO
(gain vs cap hits ρ = −0.83 over 15 arms, #53). At full data (7473 q, lr 5e-5, ~274 steps) plain DPO collapsed in all
3 draws so far (m3-dpo-data L1/L2 62.0/61.6; m3-dpo-len P1 58.1 with 518 cap hits). m3-dpo-len/-len2 (#54) showed the
data-side "shortest correct vs longer wrong" fix (LEN) overshoots: no cap hits, but answers shrink to ~130 tokens and
accuracy falls 6–13 points (margins 30–50: length is a trivially separable feature, like T3D's 3B text). Plain pairs
are already length-balanced on average (chosen 227 vs rejected 232 tokens, chosen longer 49%), so the drift is not a
pair-length bias; it is consistent with the sequence-sum length bias of the DPO gradient that SamPO (Lu et al.
2406.10957) removes by down-sampling per-token log-ratios to equal length. One SamPO draw at 3000 q gave +3.56
(p=.003, 36 cap hits; m3-dpo-len2 SP1). This job tests SamPO where plain DPO fails reliably, plus a neutral data-side
fix: **length-matched pairs** (LM), where DPO cannot use length in either direction.

**Design.** One Modal L4 job; recipe = m3-dpo-len (Qwen2.5-1.5B-Instruct; new generation over all 7473 train q:
greedy + 7 CoT, greedy + 4 PAL at T=0.8, max_new 512; MIXR label = plurality ≥5 of 13 with both formats; LoRA r16,
β 0.1, α 1 NLL, 1 epoch, lr 5e-5, reference = BASE). Each arm up to 4370 pairs (= m3-dpo-len's E, ~274 steps).
- **S1, S2:** PLAIN pairs (random label-matching vs non-matching sample, ≤2/q) with the SamPO loss; seeds 7101/7102.
- **SOUPS:** exact LoRA mean of S1, S2.
- **LM1:** length-matched pairs (finished chosen vs a finished wrong sample within 15% of its length, closest one, ≤2/q),
  plain DPO, seed 7101.
- **P1:** PLAIN pairs, plain DPO, seed 7101 (control; run last, skipped by the time guard if late).
- Greedy eval of BASE, S1, S2, SOUPS, LM1, P1 on the full GSM8K test (n=1319, max_new 512), per-item token counts.

## Prediction (written #54, before any run)
Paired exact sign tests vs BASE on the full test; cap hits = answers with ≥510 generated tokens.
- **V:** BASE 68–72; parsed ≥99%; S1, S2 each trained on ≥4000 pairs.
- **Q1 (no collapse, primary):** S1 and S2 each ≤60 cap hits and mean tokens/answer ≤1.15× BASE. Predicted PASS (P ≈ 50%).
- **Q2 (gain):** each S − BASE ≥ +2.0 with p < .05. Predicted PASS (P ≈ 45%).
- **Q3 (vs control):** mean(S) − P1 ≥ +3.0. Predicted PASS (P ≈ 65%; P1 collapsed 3/3 before).
- **C (control replicates):** P1 ≥100 cap hits. Predicted yes (P ≈ 80%). If P1 is skipped or C fails, Q3 is reported
  against the historical P1 (58.07) only as exploratory.
- **Q4 (LM):** LM1 ≤60 cap hits and LM1 − BASE ≥ +2.0 with p < .05. Predicted FAIL (P ≈ 35%).
- **Q5 (soup):** SOUPS ≥ best S seed − 0.5.
- Exploratory: SOUPS − BASE; final log-ratio margins per arm; LM pair length profile; S vs the 3000-q recipe (+3.6 typical).

## Run
`run.py 250` on Modal (expected ~215 min: smoke ~7, gen ~61, 4 × ~34 train, eval ~9).
**Back →** `python experiments/m3-dpo-sampo/analyze.py`.

## Results (Modal, 216 min, $4.25; analysed #55) — confirmatory
Full test n=1319. BASE 69.45 (16 cap hits, 224 tok). V PASS.

| arm | acc | Δ vs BASE (fixed/broken, p) | cap hits | tok/ans | final margin |
|---|---|---|---|---|---|
| S1 (SamPO) | 54.89 | −14.56 (111/303, 1e-21) | 541 | 327 | 11.8 |
| S2 (SamPO) | 58.68 | −10.77 (115/257, 1e-13) | 408 | 304 | 14.2 |
| SOUPS | 59.36 | −10.08 | 449 | 312 | – |
| LM1 (length-matched pairs) | 54.89 | −14.56 | 578 | 355 | 12.9 |
| P1 (plain) | 52.16 | −17.29 | 680 | 365 | 16.6 |

- Q1 FAIL (SamPO collapses too), Q2 FAIL, Q3 PASS (mean S − P1 +4.62; S1−P1 +2.73 p=.026, S2−P1 +6.52 p=5e-6),
  C yes (P1 680 cap hits), Q4 FAIL, Q5 PASS (+0.68 over S2, n.s.).
- Reading: SamPO and length-matched pairs only *slow* the drift (fewer cap hits than plain), they do not stop it. At
  full data / ~274 steps every variant ends with log-ratio margins 12–17 and collapses. LM pairs are length-matched
  (227 vs 227 tok) yet still drift, so drift is not a pair-length artefact at all: it is a property of long DPO
  optimisation on self-generated pairs. The per-step logs also show the NLL on chosen rising (0.20 → 0.25):
  likelihood of the chosen text falls despite the NLL term. Next: early stopping (m3-dpo-ckpt).
