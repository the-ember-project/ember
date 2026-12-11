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

## Results (#73, Kaggle 92 GPU min; `analysis.txt`) — confirmatory as pre-registered
Held-out greedy PAL, n=125/task. Training logs (pairs, steps, final log-ratio margin): counting R1 168/22/6.6–8.9, R2 123–133/16–18/
3.6–7.4, L 168/44/18–24; colored R1 177/24/9.1–10.0, R2 107–145/14–20/5.4–8.0, L 177/48/22–24. All arms valid (cap ≤ 2.4%).

| task | BASE | VOTE0 | chain | R1 | L | R2 | VOTE1 | R2−R1 (f/b, p) | R2−L (f/b, p) |
|---|---|---|---|---|---|---|---|---|---|
| counting (N) | 64.0 | 70.4 | N1 | 72.8 | 67.2 | 76.0 | 76.8 | +3.2 (5/1, .22) | +8.8 (11/0, .001) |
| | | | N2 | 72.8 | 67.2 | 78.4 | 75.2 | +5.6 (12/5, .14) | +11.2 (19/5, .007) |
| colored (P0) | 56.0 | 72.0 | F1 | 67.2 | 66.4 | 64.8 | 74.4 | −2.4 (9/12, .66) | −1.6 |
| | | | F2 | 66.4 | 65.6 | 63.2 | 78.4 | −3.2 (9/13, .52) | −2.4 |

- **H1 counting: PASS** (I predicted FAIL) on the pre-registered point-estimate criterion. R2−R1 is not significant per chain;
  pooled 17/6, p=.035 (pooling is exploratory). R2 > L is large mainly because **L (2× epochs) is worse than R1** (pooled 4/18):
  more steps on round-1 data over-optimise (margin 18–24), while a fresh round (new samples, reference reset to R1) helps.
- **H1 colored: FAIL** (coin flip predicted): R2 is below R1 in both chains.
- **H2 counting: PASS** (mean |R2−VOTE1| 2.0). **H2 colored: FAIL** (12.4; predicted PASS). The vote rises after round 1 on both
  tasks (counting 70.4 → 76.8/75.2; colored 72.0 → 74.4/78.4), but on colored greedy does not follow it.
- R1 vs BASE: counting +8.8/+8.8 (p=.05/.07; 7th/8th positive counting seeds), colored +11.2/+10.4 (p=.02/.04 — larger than
  colorfix's +5.6/+6.4).

**Exploratory (#73, `rescore_truefalse_expl.*`): a second parser gap.** On colored yes/no questions, programs that `print(is_x)`
output `True`/`False`, which `parse_pal` leaves unmatched. Greedy loses those items; the vote just abstains. Mapping True→yes,
False→no (greedy arms only; vote files store only parsed answers): BASE 56.0→56.8, F1R1 67.2→70.4, F1R2 64.8→72.0 (9 of its 10
unmatched were booleans: R2 learned the boolean style), F2R1 66.4, F2R2 63.2→65.6, L unchanged. Rescored R2−R1 +1.6/−0.8;
|R2−VOTE1| 2.4 (F1) and 12.8 (F2), mean 7.6 — H2 colored still fails, but chain F1 is consistent with the vote rule and F2 is not.
Rule for future colored runs: map booleans to yes/no options.

**Reading.** Counting: each label-free round distils the current own vote into greedy and the vote itself rises, so a 2nd round
adds (+3 to +6) — unlike GSM8K, where R2 saturated. Colored: noisy; one chain follows the vote after the boolean fix, the other
stays 13 points below it. Replication with fresh items and a 3rd round: `experiments/bbh-iter3`.
