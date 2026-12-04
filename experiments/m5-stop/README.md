# m5-stop: M5 attempt with stopped label-free DPO (2 seeds + soup) under mix7

**Why (#58).** m3-dual's control arm Cp (CoT-only MIXR-DPO on all train q, stopped at s80 by the label-free monitor)
reached mix7 81.43 on the full test (+5.00 over BASE, p=6e-7, exploratory), the best 1.5B mix7 so far; earlier trained
arms (unstopped, or soups of unstopped seeds) gained only +2.5–3.4 under mix7. M5 needs ≥83.2 at ≤1377 tok/q
(5× 3B greedy 275.4), ≥2 seeds. This job replicates the stopped recipe on a fresh gen sample with two training seeds,
adds an exact soup of the two picks, and tests a CoT-heavier vote: trained CoT samples are far more accurate than PAL
samples (m3-dual Cp: .721 vs .604), so 4 CoT + 3 PAL ("mix7c") may beat 2 CoT + 5 PAL.

**Design (Modal L4, one job, `run.py 225`).** Code = m3-dual/run.py with a new driver; `phase_mix` generates 4 CoT +
5 PAL (T=0.7) per test q: mix7 = first 2 CoT + 5 PAL (unchanged definition), mix7c = 4 CoT + first 3 PAL. Token cost
per config is estimated from total tokens (mix7 = ½ CoT tokens + PAL tokens; mix7c = CoT + ⅗ PAL), approximate.
gen0 on all 7473 train q, seed 4061 (fresh); last 500 q = monitor. Seeds S1 = 7321, S2 = 7322, pairs cap 4370, lr 5e-5,
ckpt every 20 to 160; Rule A pick (max greedy agreement with own CoT+PAL vote on the monitor). SOUP = exact LoRA
average of the two picks. Test (full GSM8K, n=1319): greedy CoT + mix7/mix7c for S1p, S2p, SOUP, BASE.

## Prediction (written #58, before any run)
Paired sign tests on the 1319 test q. M5 cap 1377 tok/q.
- **V (validity):** BASE greedy CoT 68–72; mix7 PAL exec ≥ 85% for every arm.
- **P1 (M5, roadmap definition):** mix7 of both S1p and S2p ≥ 83.2, each at ≤1377 tok/q. Predicted FAIL (~15%);
  point guess 81.5 each.
- **P2 (replicates Cp):** mix7(Sp) − mix7(BASE) ≥ +4.0 with p<.05 in both seeds. Predicted PASS (~55%).
- **P3 (CoT-heavier vote):** mix7c − mix7 ≥ +1.0 averaged over S1p and S2p, and ≥0 in each. Predicted ~35%.
- **P4 (soup):** mix7(SOUP) ≥ max(mix7 S1p, S2p) − 0.5. Predicted PASS (~65%).
- **P5:** greedy CoT Sp − BASE ≥ +3, p<.05, in both seeds; cap hits ≤ 60. Predicted PASS (~75%).
- If mix7c (exploratory config) is ≥ 83.2 in both seeds, that does **not** meet M5: mix7c was chosen after seeing
  m3-dual's sample accuracies on the test set; it would need a fresh confirmation.

- **Addendum #59, written before any run (secondary reporting, criteria P1–P5 unchanged and judged on the strict
  scorer):** scorer-audit found the strict extractor under-counts BASE greedy by ~3.3 pts (≈40% of DPO's strict greedy
  gain is answer placement). analyze.py will also report greedy and mix7 under the L2 extractor
  (`experiments/scorer-audit/lenient2.py`); M5 under L2 needs mix7 ≥ 83.67 (3B greedy L2 85.67 − 2). Predicted:
  greedy L2 gain Sp − BASE ≈ +2.5; mix7 L2 within 0.5 of strict.

## Run
- #60: CPU smoke (0.5B, SMOKE_ONLY) passed every phase incl. soup (max |delta diff| 2.7e-12) and mix (mix7c keys present); analyze.py
  ran on it (with picks forced to S1/S2). Driver change before the run: mix order is S1p, S2p, BASE, SOUP so a time-out
  loses SOUP rather than BASE. Queued Modal `run.py 225`.
CPU smoke (0.5B, HF, SMOKE_ONLY) before queuing. **Back →** `python experiments/m5-stop/analyze.py`.
