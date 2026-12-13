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
