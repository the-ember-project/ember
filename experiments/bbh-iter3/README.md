# bbh-iter3 — do label-free PAL DPO rounds keep compounding on object_counting? (replication + round 3)

## Why
bbh-iter (#73) on object_counting (N prompt): round 2 beat round 1 in both chains (+3.2/+5.6; pooled 17/6, p=.035, exploratory
pooling) and the step-matched 1-round control L was *worse* than R1 (4 epochs over-optimise: final margin 18–24). R2 landed on
R1's own held-out vote (|R2 − VOTE1| 0.8/3.2), and that vote had risen from 70.4 (VOTE0) to 76.8/75.2. So on counting each
round seems to distil the current vote, and the vote itself rises — compounding that GSM8K never showed. Two questions:
(1) does R2 > R1 replicate on fresh items and seeds, and (2) does a 3rd round add again, or does the vote saturate?

## Design
Qwen2.5-1.5B-Instruct, object_counting only, neutral N prompt, recipe identical to bbh-iter (LoRA r16, DPO β=0.1 + NLL, lr 5e-5,
2 epochs, MINV 6 of 12, ≤4 pairs/q). **Halves swapped**: bbh-iter's held-out 125 items are now the training half and its training
half is the held-out test set (no model here ever trains on it). Fresh seeds (gen0 7301; chains 7311–7314, round k gen seed
ts+100k, train seed ts+100k+50). 4 chains (2 per T4). Per chain: R1 = DPO from BASE on BASE's own-vote pairs; R2 = DPO from merged
R1 on R1's samples (reference R1); R3 = DPO from merged R1+R2 on R2's samples (reference R2). Held-out evals: BASE_N greedy,
VOTE0 (BASE maj@12), per chain R1, R2, R3 greedy and VOTE1 (R1 maj@12), VOTE2 (R2 maj@12). No step-matched control this time
(bbh-iter showed 2× epochs of round 1 is worse than R1, so R1 is the stronger 1-round baseline).

## Prediction
Metric: held-out greedy PAL accuracy on the 125 swapped held-out counting items; exact two-sided sign test on discordant pairs,
pooled over the 4 chains (sum of fixed/broken) and per chain.
- **H1 (round 2 replicates):** mean over chains R2 − R1 ≥ +1 AND pooled sign test p < .05. Predicted PASS (≈60%; expected
  R2 − R1 ≈ +3).
- **H2 (round 3 adds):** mean over chains R3 − R2 ≥ +1 AND pooled p < .05. Predicted FAIL (R3 − R2 within ±2: the own vote
  saturates near the PAL ceiling after one round of sharpening).
- **H3 (each round lands on the previous round's vote):** mean over chains and k∈{2,3} of |Rk − VOTE(k−1)| ≤ 5. Predicted PASS.
- Reported, no criterion: VOTE0 → VOTE1 → VOTE2 trajectory (does the vote rise?), R1 vs BASE_N (replicates the ~+9 to +15 of 6
  earlier seeds?), pairs and final log-ratio margin per round, train-half greedy/vote per round (`gen*_stats.json`).
- Validity: a round with cap hits (ntok ≥ 510) > comparison + 5 points doesn't count as support; a round with < 20 pairs makes
  its H untestable for that chain (reported as saturation). Unmatched > 10% in any arm → read 5 outputs before quoting.
- Caveat: n=125 per chain; pooling 4 chains on the same items is not 4× independent evidence (items shared), so the pooled p is
  optimistic about item variance; per-chain signs are reported alongside.

## Runs
CPU smoke (#73; 0.5B, HF, 2 items, MINV=1, 1 chain, SMOKE_ONLY): all 3 rounds ran (gen0, train R1, merge, gen, train R2, eval,
merge R2 onto merged R1, gen, train R3, eval) plus BASE_N/VOTE0 in 15 min; analyze.py ran on the output; swapped halves checked
(smoke held-out uids are bbh-iter train uids). Queued on Kaggle as `run.py 140` (internal phase timeout 135 min; if the last
chains' R3 doesn't finish, analyze.py reports H2 INCOMPLETE rather than judging on fewer chains).

## Results (session #74, Kaggle 88 GPU min; confirmatory)
Held-out greedy PAL, n=125 swapped held-out counting items (full output: `analysis.txt`).

| chain | R1 | R2 | R3 | VOTE1 | VOTE2 | R2 pairs (label prec.) | R3 pairs (label prec.) |
|---|---|---|---|---|---|---|---|
| C1 | 73.6 | 67.2 | 68.8 | 73.6 | 71.2 | 64 (27/44 q = .61) | 28 (9/19 = .47) |
| C2 | 64.0 | 60.0 | 63.2 | 69.6 | 61.6 | 63 (20/38 = .53) | 52 (7/31 = .23) |
| C3 | 74.4 | 72.8 | 72.0 | 74.4 | 72.8 | 62 (23/38 = .61) | 29 (12/21 = .57) |
| C4 | 70.4 | 71.2 | 68.8 | 72.8 | 72.8 | 55 (18/33 = .55) | 15 (6/11 = .55) |
BASE_N 61.6, VOTE0 70.4. R1 pairs 211 (label prec. 60/82 = .73).

- **H1 FAIL** (predicted PASS ~60%): R2 − R1 = −6.4/−4.0/−1.6/+0.8, mean −2.8, pooled 30/44 p=.13 (direction *against* R2).
- **H2 FAIL** (predicted FAIL): R3 − R2 = +1.6/+3.2/−0.8/−2.4, mean +0.4, pooled 25/23 p=.89.
- **H3 PASS** (predicted PASS): mean |Rk − VOTE(k−1)| = 3.5 over 8 (max 9.6, C2R2).
- R1 vs BASE_N replicates: +12.0/+2.4/+12.8/+8.8 (mean +9.0, pooled 75/30 p=1e-5). C2 is a weak seed (+2.4).
- Vote trajectory: VOTE0 70.4 → VOTE1 mean 72.6 → VOTE2 mean 69.6. Unlike bbh-iter (70.4 → 76.0), the vote did not rise
  after round 1 here, and R2 had no higher vote to climb to.
- Validity: no cap hits anywhere. Non-executing programs (pal=None) appear after later rounds: C1R2 11/125, C4R2 7, C4R3 15
  (R1: 0/3/0/1). These are counted wrong in both the arm and its comparison, as pre-registered; they are a real training effect
  (outputs like `trumpet + accordion + 3 * clarinets` that are not valid Python), not a parser gap. Rejected samples in every pair
  were executable, so DPO on executable-only pairs pushed mass to non-executable outputs (likelihood-displacement-like, expl.).

**Pooled with bbh-iter (exploratory):** the 6 counting R2−R1 deltas are +3.2, +5.6, −6.4, −4.0, −1.6, +0.8 (mean −0.4); with the
4 R3−R2 deltas, 10 later-round transitions average −0.1. bbh-iter's R2 > R1 (p=.035 pooled) did not replicate; it was most
likely a favourable draw (its vote also happened to rise 6 points). Round-2 pair label precision was ~.55–.61 in *both*
experiments (bbh-iter .59/.60), and per-transition precision does not track the delta (C2R3 at .23 gave +3.2): after round 1
the only items left with disagreement are hard ones whose vote is near a coin flip, and each extra round is a small, noisy
perturbation (8 or fewer steps) around the previous vote.

**Conclusion:** on BBH object_counting, label-free PAL DPO compounding (M6) fails as it did on GSM8K: one round distils the own
vote (+9 over BASE here), further rounds stay within ±6 of it with no mean gain. Each round lands near the previous model's
vote (H3), and the vote stops rising after round 1.
