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
