# bbh-iter — does label-free PAL DPO compound over 2 rounds on BBH? (M6 on a second task family)

## Why
GSM8K: a 2nd label-free DPO round never added beyond round 1 (M6 failed twice); round 2 saturates at the own vote's level.
bbh-votegap (exploratory, 10 rows from 4 experiments) suggests a rule: trained greedy ≈ BASE + (own vote − greedy gap), except on
strategy-bimodal tracking. If that rule holds, round 2 should move greedy toward *round 1's* own vote. This tests both the rule
(in a new condition) and M6 on BBH, on object_counting (neutral N prompt) and colored_objects (P0, fixed number-word parser).

## Design
Qwen2.5-1.5B-Instruct, same recipe as bbh-colorfix (LoRA r16, DPO β=0.1 + NLL, lr 5e-5, 2 epochs, MINV 6 of 12, ≤4 pairs/q),
train half = 125 items/task, held-out = 125 items/task. Fresh seeds (gen0 7201; train 7211–7214; R1 gen ts+100; R2 ts+200).
Per task, 2 chains (N1, N2 counting; F1, F2 colored), each:
- **R1**: DPO from BASE on BASE's own-vote pairs (gen0).
- **L**: same seed/data as R1 with 4 epochs (2× steps = step-matched 1-round control).
- **R2**: merge R1; sample R1 (greedy + 11 at T=0.8) on the same train items; DPO from R1 (reference R1) on R1's own-vote pairs.
- **VOTE1**: R1's held-out maj@12 (its label source's level on held-out items). Also BASE_P0, BASE_N, VOTE0 (BASE maj@12).
`analyze.py` reports all arms with exact sign tests on discordant pairs.

## Prediction
Metric: held-out greedy PAL accuracy (n=125 per task), fixed parser, exact two-sided sign test, per chain.
- **H1 (compounding, per task):** in both chains, R2 − R1 ≥ +1 AND R2 − L ≥ +1 (point estimates; p reported). Predicted:
  counting FAIL (R2 ≈ R1 ± 3, R1 already ≈ its vote); colored a coin flip (R1 was below BASE's vote in colorfix, so a 2nd round has
  room; but L may get there too).
- **H2 (vote-ceiling rule, per task):** mean over the 2 chains of |R2 − VOTE1| ≤ 6 points. Predicted PASS on both tasks.
- Reported, no criterion: R1 vs BASE and vs VOTE0 (replication of colorfix H2/H3), train-half greedy/vote of BASE and of R1
  (`gen*_stats.json`), pairs per arm, final log-ratio margin.
- Validity: an arm with cap hits (ntok ≥510) > comparison + 5 points doesn't count as support; R2 with <20 pairs makes H1/H2
  untestable for that chain (round 2 had nothing to learn from — itself a saturation result, reported as such).
- Caveats: n=125 detects only ~+8; H1 uses point estimates so it can pass on noise (sign tests reported alongside).

## Runs
CPU smoke (#72; 0.5B, HF, 2 items/task, MINV=1, SMOKE_ONLY): gen0, chains N1 and F2 (train R1, merge, gen R1, train R2,
eval R1/R2/VOTE1, train L, eval L), base eval BASE_P0/BASE_N all ran (~32 min); analyze.py ran on partial output. Queued on
Kaggle as `run.py 150`.
