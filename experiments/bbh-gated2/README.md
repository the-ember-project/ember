# bbh-gated2 (#78): is the multi-task model's tracking shortfall data starvation? Does the web_of_lies transfer replicate?

## Background
bbh-gated (#77): one label-free PAL DPO model on the train halves of 6 BBH tasks kept the non-tracking single-task gains in full
(+7.2/+11.2, ≈ own vote −2) with no harm on 6 untrained tasks (+1.9/+3.4), but tracking_5/7 gained only +10.8/+29.6 (single-task
refs 43/68; seeds split widely). Tracking had only 35 labelled questions / 95 of 987 pairs (coverage .14 at MINV=6/12).
Exploratory: web_of_lies (never trained) +12.8 in both seeds (p=.048 each).

## Design
Same code, prompts, halves, hyper-parameters as bbh-gated; fresh gen seed 7811 (new samples → new labels).
- **G1–G3** (train seeds 7821–7823): plain multi-task pairs (as bbh-gated).
- **W1–W3** (7824–7826): identical pairs, but every tracking pair repeated ×3 (~285 of ~1177 pairs). Same lr/epochs → more steps.
- Eval: held-out greedy PAL on 12 tasks (IN 6 + OUT 6, n=125 each, penguins 73), BASE + 6 arms. No VOTE.
G* on GPU0, W* on GPU1 (sequential within lane).

## Prediction
Metric: held-out greedy PAL accuracy (strict parser as saved), gains vs BASE per seed; protocol effects judged on seed-level means.
- **H1 (upweighting fixes tracking):** mean W tracking gain (pooled tracking_5+7, n=250) − mean G tracking gain ≥ **+8**, AND the
  worst W seed > mean G. Predicted: W ≈ +28, G ≈ +18 → difference ~+10 but noisy; P(pass) ≈ 45%.
- **H2 (no cost elsewhere):** mean W non-tracking IN gain (n=500) ≥ mean G non-tracking gain − 2. Predicted PASS (~75%).
- **H3 (web_of_lies transfer replicates):** over all 6 trained models, mean wol gain (n=125) ≥ **+6** and ≥4 of 6 seeds > 0.
  Predicted ~45% (bbh-gated's +12.8 may be a selection-of-1-in-6 fluke).
- **H4 (no harm on other OUT, n=573):** mean gain over all 6 models on OUT excluding wol ≥ −2. Predicted PASS (~80%).
- Reported, no criterion: G-arm IN pooled gain (replication of bbh-gated's +8.7/+17.1), per-task tables, cap hits (ntok ≥510),
  final log-ratio margin (W expected higher; if W margin >20 and W tracking < G, attribute to over-optimisation, not data).
- Validity: an arm with cap hits > BASE + 5 points on IN or OUT is flagged; H1–H4 reported with and without it.

## Runs
CPU unit checks (#78): build_pairs IN vs INW (tracking ×3 only), analyze.py on renamed bbh-gated outputs OK; full flow = bbh-gated (smoke-tested #77) + in-job smoke. Queued Kaggle run.py 180 (JOB_MIN 165).
Kaggle run 2026-12-14: complete, 191 GPU min (163 min wall), all 6 arms valid (cap hits ≤1.6% everywhere, BASE OUT 7.4%).

## Results (confirmatory; `analysis.txt`, session #79)
Gen (fresh seed 7811): tracking label coverage .10/.15 (28 labelled q, precision 1.00 — vs bbh-gated .14/.14 at precision .88/.94).
Seed gains vs BASE (held-out greedy PAL):

| | G1 | G2 | G3 | W1 | W2 | W3 |
|---|---|---|---|---|---|---|
| TRACK (n=250, BASE 34.8) | +45.2 | +35.2 | +42.8 | +25.6 | +53.6 | +62.0 |
| NONTRACK IN (n=500, BASE 70.0) | +11.4 | +10.6 | +11.2 | +9.8 | +7.0 | +11.2 |
| web_of_lies (n=125, BASE 48.8) | +0.8 | +12.8 | +15.2 | +5.6 | +12.8 | +9.6 |
| OUT excl. wol (n=573) | −0.7 | +1.9 | +0.7 | −2.3 | −2.4 | +2.3 |
| final log-ratio margin | 18.5 | 14.9 | 17.0 | 29.6 | 25.1 | 27.0 |

- **H1 FAIL:** W−G tracking +6.0 (< +8; Welch t 0.53) and worst W (+25.6) < mean G (+41.1). W's seeds span 26–62.
- **H2 PASS (narrow):** W non-tracking +9.3 ≥ G +11.1 − 2 = 9.1.
- **H3 PASS:** wol mean +9.5 over 6 models, 6/6 > 0 (3/6 individually p<.05). With bbh-gated: 8/8 models positive, mean +10.3.
  Not a format artefact: BASE answers 120/125 at 50.8%; trained models answer 108–119 at 57–67%; Yes/No balance unchanged.
  No simple program feature explains it (`= not` chains are not more accurate after training). Mechanism open.
- **H4 PASS:** OUT excl. wol mean −0.1.
- Reported: G-arm IN pooled +22.7/+18.8/+21.7 — far above bbh-gated's +8.7/+17.1, with *fewer* tracking labels. G tracking +41 mean
  ≈ single-task references (43/68). So bbh-gated's tracking shortfall was a seed/gen draw (possibly its 11 wrong-label tracking pairs;
  exploratory), not multi-task interference. W margins 25–30 (> 20) with the widest seed spread → upweighting over-optimises (W1).
- Exploratory: W arms hurt navigate (−9.6/−8.0/−1.6; G: +2.4/0/+3.2).
- Conclusion: one label-free multi-task PAL DPO model reproduces the single-task gains on all 6 trained tasks (IN +21 mean over 3
  seeds), does no harm on 5 untrained tasks, and transfers +10 to web_of_lies (replicated). Upweighting tracking is unnecessary.
