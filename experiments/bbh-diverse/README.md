# bbh-diverse: does restoring sampling diversity let a 2nd label-free round add? (session #74)

## Why
bbh-iter3 (#74) showed that a 2nd/3rd label-free PAL DPO round on BBH object_counting adds nothing (10 later-round transitions
average −0.1), as on GSM8K. Its saved samples point to the mechanism: on the train half, round 1 collapses sample diversity.
Distinct answers per item fall 3.34 → ~1.5, unanimous items 5% → 53–70%, pass@11 92.8 → 82–86, and the vote−greedy gap 6.4 → ~1.
The held-out VOTE1 − R1 gap is ~2 vs VOTE0 − BASE 8.8. Self-training can only distil the vote−greedy gap, and round 1 used it up.
Prior work: EVOL-RL (arXiv 2509.15194) names this "selection-induced diversity collapse" in label-free majority-vote RL and fixes
it with a novelty reward. Earlier: "Self-Improvement Reversal" (2407.05013) and "Where does output diversity collapse in
post-training?" (2604.16027). The new test here is the cheapest offline-DPO fix: sample round 2 at a higher temperature.

## Design
Qwen2.5-1.5B-Instruct, object_counting, N prompt, bbh-iter3's halves (125 train / 125 held-out), fresh seeds (gen0 7401, chains
7411–7414). Per chain: R1 = DPO on BASE's own-vote pairs (as in bbh-iter3). Merged R1 is resampled on the train half (11 samples +
greedy) at **T=0.8 (R2a, control, = bbh-iter3's round 2)** and at **T=1.2 (R2h)**, with the same gen seed and the same train seed.
DPO with reference R1 on each. Held-out arms: R1 greedy, R2a, R2h, VOTE1a (R1 maj@12 at T=0.8), VOTE1h (T=1.2), plus BASE_N and
VOTE0. Kaggle 2×T4, 2 chains per GPU. `run.py` (derived from bbh-iter3), `analyze.py`.

## Prediction
Metric: held-out greedy PAL accuracy on 125 items; exact two-sided sign test on discordant pairs, pooled over the 4 chains.
- **H1 (diversity restored, train half):** mean over chains, R1's T=1.2 samples have distinct answers per item ≥ 1.5× the T=0.8
  samples AND pass@11 ≥ +5 points. Predicted PASS.
- **H2 (vote headroom restored, held-out):** mean over chains (VOTE1h − R1) ≥ (VOTE1a − R1) + 2. Predicted FAIL (~35%): extra
  diversity at T=1.2 is mostly noise, and the vote does not get more accurate.
- **H3 (main):** mean over chains R2h − R2a ≥ +1 AND pooled sign test p < .05. Predicted FAIL (~25%; expected R2h − R2a ≈ 0 ± 3).
- Reported, no criterion: R2a − R1 and R2h − R1 (a replication of bbh-iter3's null), pairs and pair-label precision per arm, the
  train-half vote at each temperature, executable-program rate at T=1.2.
- Validity: an arm with cap hits (ntok ≥ 510) > comparison + 5 points, or non-executing programs > 10%, doesn't count as support;
  read 5 outputs before quoting it. Chains where an arm has < 20 pairs are reported as such.
- Caveat: the 4 chains share the same items, so the pooled p is optimistic. Per-chain signs are reported alongside.

## Runs
CPU smoke (#74; 0.5B, HF, 2 items, MINV=1, 1 chain, SMOKE_ONLY): gen0, R1 train, merge, gen T=0.8 + train R2a, gen T=1.2 + train
R2h, eval (R1, R2a, R2h, VOTE1a, VOTE1h), BASE_N/VOTE0 all rc=0 in 18 min; analyze.py runs on the output. Queued on Kaggle as
`run.py 140`.
