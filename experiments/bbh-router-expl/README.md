# bbh-router-expl: label-free per-task routing between trained PAL and CoT voting (1.5B)

Exploratory: post-hoc analysis of existing bbh-match3b / bbh-hybrid-swap eval-half outputs, which I have already seen
(per-task accuracies are known to me, so this cannot be confirmatory). Purpose: decide whether a label-free per-task router
could plausibly lift the 1.5B to the M5-BBH bar (3B CoT greedy 59.1 − 2 = 57.1 macro, 22 tasks) and is worth a fresh
confirmatory run, or whether M5-BBH should be closed as "needs scale". Context: post-hoc oracle per-task choice = 62.0.

Rule (fixed before computing, no labels used): per task, estimate each route's stability as a pairwise-agreement probability.
- CoT route: probability two distinct CoT samples (of 10, t>0) give the same parsed answer (unparsed never agrees), item-mean.
- PAL route: probability the two independently trained 22-task PAL models (job B seeds H1, H2) give the same parsed greedy answer.
Pick the PAL route (HG2_22: trained PAL greedy + 1 CoT, per seed) if its agreement > the CoT route's, else CV10 (CoT maj@10).
Metric: ALL22 macro, mean over the two seeds. Bar for a confirmatory follow-up: ≥ 57.1. Also report a CV5 variant for cost.

## Results (exploratory, session #97) — `results.txt`
- Router picks PAL on 12 tasks (tracking×3, counting, colored, boolean, multistep, navigate, penguins, geometric, hyperbaton,
  ruin), CoT on 10 (logical deduction×3, date, temporal, wol, disambiguation, movie, salient, snarks). Agrees with the better seed-mean method
  on 19/22 (misses: boolean, geometric; ruin tie).
- **Router(PAL vs CV10) 58.2 macro vs 3B CoT greedy 59.1** (−0.9; pooled sign test p=.34/.69 per seed), HG2_22 55.8,
  CV10 48.4; 1096 tokens/item = 4.2× 3B greedy (routing probe with the second adapter not counted).
  Router(PAL vs CV5): 56.8, 2.4×.
- Exploratory only (items seen). Confirmatory test queued: `../bbh-router/`.
