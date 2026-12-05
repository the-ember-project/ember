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

## Results (#61; Modal L4, 169 min, $3.32) — confirmatory for P1–P5
Both seeds picked s40 by Rule A (monitor agreement S1 .9315, S2 .9292 vs BASE .911); final margins at s40 1.03/0.74
(s160: 13.3/12.3, i.e. the stop avoided the drift). Full GSM8K test, n=1319, strict scorer:

| arm | greedy CoT | cap hits | mix7 (tok/q) | mix7c (tok/q) | PAL exec |
|---|---|---|---|---|---|
| S1_s40 | 72.25 | 20 | 79.61 (1176) | 80.52 (1381) | .881 |
| S2_s40 | 74.37 | 26 | 79.76 (1229) | 81.65 (1474) | .873 |
| SOUP | 72.93 | 23 | 79.68 (1207) | 81.50 (1440) | .885 |
| BASE | 69.75 | 16 | 77.33 (1122) | 78.24 (1298) | .897 |

- **V PASS** (BASE greedy 69.75; every arm's PAL exec ≥ .85).
- **P1 (M5) FAIL**: mix7 79.61 / 79.76 vs 83.2 needed (predicted fail; point guess 81.5 was too high).
- **P2 FAIL**: mix7 Sp − BASE +2.27 (92/62, p=.019) and +2.43 (97/65, p=.015): significant but below +4.0. m3-dual's
  Cp +5.0 does not replicate; it was a high draw (its BASE mix7 76.4 was also ~1 pt below this run's 77.3).
- **P3 PASS**: mix7c − mix7 +0.91 (p=.22) and +1.90 (p=.008), mean +1.41 ≥ 1.0, both ≥ 0. But mix7c costs 1381–1474
  tok/q (S2 over the 1377 cap without early stopping).
- **P4 PASS**: SOUP mix7 79.68 ≥ 79.26; SOUP vs either seed ±0.08 (p=1). Soup = seeds again.
- **P5 FAIL**: greedy Sp − BASE +2.50 (p=.033, below +3) and +4.62 (p=5e-5); cap hits 20/26 (≤60 OK).
- L2 (secondary): greedy BASE 73.01, S1 73.69 (+0.68, p=.58), S2 75.59 (+2.58, p=.02); mix7 BASE 78.09, S1 79.61
  (+1.52, p=.13), S2 80.36 (+2.27, p=.02). M5 under L2 (≥83.67) FAIL. Under L2 the S1 greedy gain is null.

**Reading.** Stopped label-free DPO is a reliable but modest gain: greedy +2.5/+4.6 strict (+0.7/+2.6 L2), mix7
+2.3/+2.4. It does not get mix7 near 3B. The training gain shrinks under voting again (≈ the +2.5–3.4 of earlier arms).

**Exploratory (#61, offline from saved samples; selection on the test set, so not evidence):** each q has greedy + 4
CoT + 5 PAL. Using all 10 voters (greedy first, plurality, ties → earliest): S1 82.18, S2 82.41, SOUP 82.87, BASE
79.15. With lossless PAL-first early stopping (strict-lead rule; tokens charged at format means, approximate) these
cost 1306 / 1373 / 1332 / 1269 tok/q, i.e. within the 1377 cap. Best of 60 configs per arm 82.4–82.9. Oracle (any of
10 correct) 92.6–93.3. So more voters, not mixing ratio, is the remaining lever; still ~0.5–1 pt short of 83.2.
Tested with fresh seeds in `experiments/m5-vote10/`. Script: `experiments/m5-vote10/sweep.py`.

## Exploratory addendum (#62): where the training gain goes under voting (`decompose.py`)
Cross-arm votes on the saved test mix rows (n=1319, strict, same vote/tie rule). Exploratory: configs not pre-registered.

| config | BASE | S1p | S2p | SOUP |
|---|---|---|---|---|
| greedy | 69.75 | 72.25 (+2.50) | 74.37 (+4.62) | 72.93 (+3.18) |
| CoT-only vote (greedy + 4 CoT) | 75.36 | 78.70 (+3.34, p=9e-4) | 80.29 (+4.93, p=6e-7) | 80.21 (+4.85) |
| PAL-only vote (5 PAL) | 69.98 | 72.10 (+2.12, p=.05) | 71.57 (+1.59, p=.13) | 73.24 (+3.26) |
| mix7 (2 CoT + 5 PAL) | 77.33 | 79.61 (+2.27) | 79.76 (+2.43) | 79.68 (+2.35) |
| mix7, trained CoT + BASE PAL | — | 79.53 (+2.20) | 77.48 (+0.15) | 79.15 (+1.82) |
| mix7, BASE CoT + trained PAL | — | 78.24 (+0.91) | 78.47 (+1.14) | 79.08 (+1.74) |

- mix7 equals the 5-PAL vote on 80–83% of items in every arm, so mix7 is PAL-dominated.
- **The training gain doesn't shrink under voting as such. It shrinks under PAL-dominated voting.** Under a CoT-only
  5-vote the gain is +3.3/+4.9, as large as or larger than the greedy gain (+2.5/+4.6). The CoT-only DPO moves PAL programs
  only +1.6 to +3.3, and mix7 follows the PAL gain.
- For the trained seeds, the CoT-only 5-vote (78.7/80.3) is about equal to mix7 (79.6/79.8). For BASE, PAL voters are
  worth +2.0 (75.4 → 77.3). After training, CoT voters are worth about as much as PAL voters.
- Cross-check on m3-dual (C_s80, a different draw): PAL-vote gain +5.0, mix7 gain +5.0. Its 81.4 came from an unusually
  large PAL improvement, which fits the "high draw" reading. (m3-dual saved only 2 CoT samples, so it has no 5-CoT vote.)
- Implication: CoT-heavier votes (V10 = greedy + 4 CoT + 5 PAL, queued as m5-vote10) should keep more of the training gain.
  m5-vote10's P3 tests that on a fresh draw.
