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

## Results (session #75; Kaggle run 1, 75 GPU min, all arms valid: noexec ≤4.8%, cap 0) — confirmatory
Full output: `analysis.txt`. Held-out greedy, n=125. BASE_N 61.6, VOTE0 74.4.

| chain | R1 | R2a (T0.8) | R2h (T1.2) | VOTE1a | VOTE1h | R2a−R1 | R2h−R1 | R2h−R2a |
|---|---|---|---|---|---|---|---|---|
| C1 | 67.2 | 72.8 | 73.6 | 68.0 | 69.6 | +5.6 (10/3) | +6.4 (12/4) | +0.8 (6/5) |
| C2 | 66.4 | 78.4 | 73.6 | 68.0 | 71.2 | +12.0 (16/1) | +7.2 (13/4) | −4.8 (2/8) |
| C3 | 68.8 | 71.2 | 70.4 | 69.6 | 68.8 | +2.4 (9/6) | +1.6 (11/9) | −0.8 (6/7) |
| C4 | 72.8 | 72.8 | 77.6 | 72.0 | 73.6 | 0.0 (5/5) | +4.8 (6/0) | +4.8 (7/1) |
| mean | 68.8 | 73.8 | 73.8 | 69.4 | 70.8 | +5.0 (40/15, p=.001) | +5.0 (42/17) | 0.0 (21/21, p=1) |

- **H1 FAIL** (predicted PASS): T=1.2 raised distinct answers per item 1.45 → 2.16 (ratio 1.49, threshold 1.5 — a near miss) but
  pass@11 only +2.6 (threshold +5); unanimous items 67% → 32%. The extra diversity is mostly wrong answers.
- **H2 FAIL** (predicted FAIL): VOTE1h−VOTE1a = +1.4 (threshold +2).
- **H3 FAIL** (predicted FAIL): R2h−R2a mean 0.0, pooled 21/21. Higher-temperature round-2 sampling doubled the pairs (56–93 →
  111–144) and raised pair-label precision (.53 → .69) but did not change held-out greedy.

### The surprise: the control replicated the *opposite* of bbh-iter3 (exploratory)
R2a is exactly bbh-iter3's round 2 (same code path — checked with `diff`, same halves, same prompt; only seeds differ). There it gave
R2−R1 = −2.8 (30/44); here +5.0 (40/15). R2 also beat R1's own vote here (R2a − VOTE1a = +4.4), against bbh-iter3's "rounds land on
the previous vote". Readings:
- **Seed noise dominates.** Within one experiment all chains train R1 on the *same* gen0 pairs, so R1's spread is training-seed noise
  alone: sd 4.7 (bbh-iter3) and 2.8 (here) points on n=125. Per-chain sign tests count only item noise, so per-experiment pooled p
  values (bbh-iter .035, bbh-iter3 .13, here .001) are far too optimistic about the *protocol* effect.
- **Pooled over all 10 T=0.8 round-2 transitions in 3 experiments:** mean R2−R1 = +1.8 (sd 5.3), pooled 87/65, sign-test p = .09
  (and still optimistic). Best estimate: a 2nd round adds ~+1 to +2 on counting, not distinguishable from 0 with this design.
- The diversity-collapse mechanism (#74) does not explain the difference: R1's T=0.8 train-half vote−greedy gap is ≈0 in every
  chain here too, yet R2a gained. So "nothing left to distil" is not the reason bbh-iter3's round 2 failed; the #74 mechanism claim
  is downgraded to "diversity collapses (measured), effect on round 2 unproven".
