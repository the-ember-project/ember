# m5-vote10: M5 attempt with more voters + lossless early stopping (fresh seeds)

**Why (#61).** m5-stop (confirmatory) failed M5: stopped label-free DPO gave mix7 79.6/79.8 vs the 83.2 bar. An
offline sweep of its saved samples (exploratory, chosen on the test set) showed the 10-voter vote — greedy CoT + 4 CoT
+ 5 PAL samples — reaching 82.2/82.4 (seeds) and 82.9 (soup), at ≤1377 tok/q once lossless PAL-first early stopping
is applied. This job tests that configuration on a fresh draw of the whole procedure (new gen sample, new training
seeds, new test sampling seed), so the config choice is not fitted to these samples. Caveat: same 1319 test
questions as every earlier GSM8K run (no held-out item set exists; noted by the 11-29 review).

**Design (Modal L4, `run.py 230`).** run.py = m5-stop/run.py with: seeds gen 4081, S1 7331, S2 7332, test-sampling
seed 4091 (m5-stop used 4061/7321/7322/default 4041); 8 PAL samples per q instead of 5 (MIX_KP=8; mix7 = first 2 CoT +
first 5 PAL, unchanged); per-sample token counts (`cot_ntok`, `pal_ntok`) saved in the mix rows so the early-stopping
cost is exact. Everything else unchanged (pairs cap 4370, lr 5e-5, ckpts 20..160, Rule A pick, exact soup).

**Configs (fixed now).**
- **V10** = greedy CoT + CoT samples 1–4 + PAL samples 1–5; plurality vote, ties → earliest in that order (same
  `vote()` as before). Cost with **lossless early stopping**: voters are revealed in the order PAL 1–5, greedy, CoT
  1–4; stop as soon as the leader's count > runner-up's count + remaining voters (then the answer equals the full
  vote's). Cost = summed exact tokens of revealed voters (greedy tokens from the test eval file).
- **V13** = V10 + PAL samples 6–8 (same rule, PAL 1–8 first). Secondary.

## Prediction (written #61, before any run)
Full GSM8K test, n=1319, strict scorer, paired sign tests; arms S1p, S2p (Rule-A picks), SOUP, BASE.
- **V (validity):** BASE greedy 68–72; PAL exec ≥ .85 for every arm; V10 answer == full-vote answer on every item
  (early stopping lossless by construction — checked).
- **P1 (M5):** V10 ≥ 83.2 **and** V10 early-stopped tok/q ≤ 1377 for both S1p and S2p. Predicted FAIL (~20%); point
  guess 82.3 each, ~1300–1380 tok/q.
- **P2 (more voters help):** V10 − mix7 ≥ +1.5 with p<.05 in both seeds. Predicted PASS (~75%); m5-stop draw had +2.6.
- **P3 (training still helps under V10):** V10(Sp) − V10(BASE) ≥ +2.0 with p<.05 in both seeds. Predicted ~55%.
- **P4 (V13 headroom, secondary):** V13 − V10 ≥ +0.3 averaged over S1p, S2p; report V13 ES tok/q. Predicted ~50%.
- Also reported (no criterion): mix7, mix7c, greedy, L2 scores, cap hits, SOUP.
- If P1 fails but SOUP or V13 alone reaches 83.2, that is **not** M5 (P1 is per-seed V10).

## Run
CPU smoke (0.5B, SMOKE_ONLY) before queuing. **Back →** `python experiments/m5-vote10/analyze_v10.py`.
Modal L4 run 2026-12-05, 179 min, ~$3.51. Picks (label-free monitor, Rule A): S1_s40, S2_s40 (both 40 steps; final margins at
s40 0.72 / 0.16). Raw outputs in `gpu-output/`; printed analyses in `results_v10.txt`, `results_mix7_L2.txt` (the latter is the
m5-stop analyze.py; its P-labels are m5-stop's criteria, not this experiment's).

## Results (confirmatory, session #63; full test n=1319, strict scorer)
| arm | greedy | cap hits | mix7 | V10 (ES tok/q) | V13 (ES tok/q) | PAL exec |
|---|---|---|---|---|---|---|
| S1p (S1_s40) | 73.16 | 12 | 79.91 | **82.26** (1300) | 83.02 (1512) | .900 |
| S2p (S2_s40) | 72.40 | 12 | 79.00 | **81.50** (1279) | 81.65 (1492) | .904 |
| SOUP | 73.09 | 12 | 78.85 | 80.74 (1284) | 81.35 (1508) | .907 |
| BASE | 69.67 | 15 | 77.56 | 80.06 (1312) | 80.29 (1500) | .901 |

- **V: PASS.** BASE greedy 69.67 (in 68–72); PAL exec ≥ .90 all arms; V10 = full-vote answer by construction (strict-lead stop).
- **P1 (M5): FAIL.** V10 82.26 / 81.50 at 1300 / 1279 tok/q; need 83.2. Short by 0.94 / 1.70. (Point guess was 82.3 each.)
- **P2: PASS.** V10 − mix7 +2.35 (56/25, p=8e-4), +2.50 (73/40, p=0.002).
- **P3: MIXED → FAIL.** S1p +2.20 (82/53, p=0.016) PASS; S2p +1.44 (74/55, p=0.11) FAIL. Training adds only +1.4–2.2 under V10;
  the untrained BASE V10 (80.06) carries most of the way.
- **P4: PASS** (mean V13 − V10 +0.45), but V13 costs 1492–1512 tok/q, over the 1377 cap; S1p V13 83.02 still < 83.2.
- SOUP is worse than either seed here (V10 80.74; SOUP − BASE +0.68, p=0.49) — contrary to the soup-≈-best-seed default.
- **L2 scorer (exploratory but important):** greedy BASE 73.01, S1 73.84, S2 74.15 → training gain +0.83 (p=0.46) / +1.14
  (p=0.31); mix7 gain +1.14 / +0.76, n.s. Under the intended-answer scorer, BASE gains +3.3 pts and the trained seeds only
  +0.7 / +1.8: most of this draw's strict greedy gain (+3.5 / +2.7) is answer-format repair, not reasoning. scorer-audit #59
  had estimated ~40% shrinkage; here it is ~70%.

**Verdict.** M5 not met (third design: m3-dpo-label, m5-stop, m5-vote10). The vote structure got closer (best seed −0.9) but the
gap is now mostly inference-side, and the label-free training gain under the right scorer is ~+1 greedy at 40 steps.
- **V10 under L2** (`l2_v10.py`, exploratory; CoT answers re-extracted with lenient2, PAL unchanged; strict numbers reproduce
  analyze_v10 exactly): S1p 82.56, S2p 82.64, BASE 81.65 → training +0.91 (p=0.32) / +0.99 (p=0.27). Under the intended-answer
  scorer the untrained vote is within ~1 pt of the trained ones; M5 under L2 (≥83.67) also fails.
- ORM weighting as a next lever is not possible offline here: the saved rows keep only answer tails, and the RM needs full texts.


## Review 2026-12-06 (session #64)
'SOUP below both seeds' holds for mix7/V10, not greedy (SOUP greedy 73.09 lies between 72.40 and 73.16). The 'mostly format repair' reading holds for these s40 seeds (~70–75%); earlier stopped picks keep more under L2 (~40–50% format), so across runs the format share is 40–75%.
