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
