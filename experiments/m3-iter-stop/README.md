# m3-iter-stop: does label-free DPO compound over two rounds when each round is stopped by the self-vote monitor? (M6 retry)

**Why.** m3-dpo-ckpt (#56) showed a label-free monitor (greedy agreement with the model's own CoT+PAL vote on 500
held-out train q) picks the best DPO checkpoint exactly (Spearman 1.00/0.98 with test accuracy; picks +5.16/+4.17 while
the final checkpoints collapsed to −16). The earlier M6 attempt (m3-dpo-iter, #51) failed (round 2 −4.5/−0.4) with no
stopping and large round-2 margins. With a stopping rule, round 2 can at worst return its starting model (step 0 is a
candidate), so the question becomes: does a second round on fresh questions, labelled by the improved model's own vote,
add accuracy beyond one stopped round on all the questions?

**Design.** One Modal L4 job per chain (chain A here; chain B = `experiments/m3-iter-stop-b`, same code, other seeds).
Recipe as m3-dpo-ckpt (Qwen2.5-1.5B-Instruct; 1 greedy + 7 CoT, 1 greedy + 4 PAL at T=0.8; MIXR label = plurality ≥5 of
13 with both formats; plain pairs ≤2/q; LoRA r16, β 0.1, NLL α 1, lr 5e-5 linear warmup/decay, cap 4370 pairs).
GSM8K train shuffled (seed 2029): rows 0–3486 = **A**, 3487–6972 = **B**, 6973–7472 = **monitor** (never in pairs).
1. gen0: BASE samples all 7473 q.
2. **R1**: DPO from BASE on A pairs, checkpoint every 20 steps (≤160 steps). Rule A on the monitor (BASE's self-vote
   labels): pick the candidate (BASE or a checkpoint) with the highest agreement; ties → earlier. → **R1p**. Merge → R1m.
3. gen2: R1m samples B + monitor (fresh labels from R1m's own vote).
4. **R2**: DPO from R1m (reference = R1m) on B pairs, checkpoints every 20; Rule A on the monitor with R1m's labels → **R2p**.
5. **C** (data-matched 1-round control): DPO from BASE on A∪B pairs (gen0 samples), checkpoints every 20 (≤160 steps),
   Rule A with BASE labels → **Cp**. (Same pair budget per round as R1/R2 combined; reference BASE.)
6. Full GSM8K test (n=1319), greedy: BASE, R1p, R1m (merge check), R2p, R2 final, Cp.
Seeds chain A: gen 4041/4042, train 7201. Chain B: gen 5051/5052, train 7202.

## Prediction (written #56, before any run)
Metric: greedy accuracy on full GSM8K test, paired sign test. Cap hits = ntok ≥510. Per chain:
- **S1** (round 1 at half data, stopped): R1p − BASE ≥ +2, p<.05. Predicted PASS (~+3.5).
- **S2** (compounding, decisive): R2p − R1p ≥ +1.0. Predicted mean over chains +0.8; P(PASS per chain) ~40%.
- **S3** (beyond the 1-round control): R2p − Cp ≥ +1.0. Predicted FAIL in ≥1 chain (~35% per chain).
- **S4** (iterating with the monitor is safe): R2p ≥ R1p − 0.5. Predicted PASS (~80%).
- **S5**: R2p cap hits ≤ 60. Predicted PASS.
- **M6 counts as met** only if S2 and S3 pass in both chains (roadmap: ≥+1 over round 1 in ≥2 chains, beyond a
  data-matched 1-round control).
- Validity: BASE 68–72; |R1m − R1p| ≤ 1.0 (merge); parse ≥99%; R1p ≠ BASE (else round 2 is not a second round; report).
- Exploratory: monitor-agreement trajectories, picked steps, log-ratio margins, round-2 pair count and label agreement.

## Run
CPU smoke (0.5B, HF, SMOKE_ONLY) passed every phase incl. merge, max_steps, picks; analyze.py ran on its output. `run.py 250` on Modal (chain A) and `experiments/m3-iter-stop-b/run.py 250` (chain B). Analysis: `analyze.py [dir]`.

## Results — chain A (Modal, 206 min, $4.04; confirmatory)
Full GSM8K test n=1319, BASE 69.75. Rule-A picks: R1 s40, R2 s40, C s40 (all early; finals drifted).
| arm | acc | vs BASE | cap hits | tok |
|---|---|---|---|---|
| R1p (half data, stopped) | 75.21 | +5.46 (136/64, p=4e-7) | 2 | 233 |
| R1m (merged) | 75.13 | +5.38 | 5 | 233 |
| R2p (round 2, stopped) | 75.13 | +5.38 (168/97) | 13 | 232 |
| R2 final (no stop) | 71.87 | +2.12 (p=.12) | 314 | 305 |
| Cp (1 round, all data, stopped) | 74.53 | +4.78 (p=1e-5) | 18 | 220 |
- **S1 PASS** (+5.46). **S2 FAIL** (R2p − R1p = −0.08, 98/99). **S3 FAIL** (R2p − Cp = +0.61, 112/104, p=.63).
  **S4 PASS** (−0.08 ≥ −0.5). **S5 PASS** (13). Validity all pass. **M6 not met** (needs S2+S3 in both chains;
  chain A already fails). Chain B still queued as a replication.
- Monitor: R2 rose only 94.39 → 95.07 (R1: 90.97 → 94.30). Round 1 already closes most of the greedy-vs-own-vote gap.
- Half data stopped (R1p +5.46) ≥ all data stopped (Cp +4.78): more questions don't help once stopping is used.

**Exploratory diagnosis (gen files, train split half B, 3986 q; contaminated split, relative only):**
| generator | CoT sample acc | PAL sample acc | vote acc | labelled q | label prec | q with ≥1 wrong CoT (pairable) |
|---|---|---|---|---|---|---|
| BASE (gen0) | 76.1 | 66.8 | 89.1 | 3423 | 95.9 | 1753 |
| R1m (gen1) | 81.8 | 68.4 | 92.4 | 3546 | 96.8 | 1424 |
Round 1 lifts CoT samples +5.7 but PAL only +1.6, so the vote (+3.3) rises less than the policy; round 2 gets
slightly better labels but 19% fewer informative questions and a much smaller greedy-vs-vote gap to close.
Reading: label-free DPO here is *sharpening* toward the model's own vote (cf. Huang et al. 2024 "self-improvement
via sharpening"); it saturates once greedy ≈ vote. Compounding would need the label source (vote) itself to improve
— e.g. train the PAL format too, so the vote rises in step. Hypothesis for a next M6 attempt, untested.

Chain B (#58): S2 PASS (+2.96), S3 point PASS (+2.12, p=.09) → M6 not met overall (needs both chains). See
`experiments/m3-iter-stop-b/README.md`.
