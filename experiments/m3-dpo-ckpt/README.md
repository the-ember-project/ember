# m3-dpo-ckpt: can a label-free monitor stop label-free DPO before it drifts?

**Why.** Every loss/pair fix at full data has failed: plain DPO (4/4 draws), SamPO (2/2: −14.6/−10.8, 541/408 cap
hits), length-matched pairs (−14.6) all collapse into verbose self-revision at 7473 q, lr 5e-5, ~274 steps
(m3-dpo-sampo, #55). LEN pairs overshoot into brevity (#54). What all collapsed arms share is optimisation length:
final log-ratio margins 12–17 vs 2–4 for the working 3000-q arms. So the next lever is *when to stop*, not the loss.
This job maps accuracy along the training trajectory and tests a label-free stopping rule, which is what an iterated
(M6) loop needs to be safe without labels.

**Design.** One Modal L4 job; recipe = m3-dpo-sampo P1 (Qwen2.5-1.5B-Instruct; fresh generation over all 7473 train q:
greedy + 7 CoT, greedy + 4 PAL at T=0.8; MIXR label = plurality ≥5 of 13 with both formats; plain pairs ≤2/q; LoRA r16,
β 0.1, α 1 NLL, 1 epoch, lr 5e-5 linear warmup/decay, reference = BASE, cap 4370 pairs).
- The last 500 train q in gen order are a **monitor**: never in pairs. Their self-vote (MIXR) label is the only "label"
  used for selection (no gold).
- **P1, P2**: plain DPO, seeds 7101/7102; LoRA checkpoint every 40 steps (s40 … s240) + final (~255 steps).
- Every checkpoint (and BASE) is evaluated greedy on the monitor (agreement with the self-vote label, cap hits) and on the
  full GSM8K test (n=1319).
- **Rule A** (label-free): per seed, pick the candidate (BASE or a checkpoint) with the highest monitor agreement with the
  self-vote label, over monitor items that have a label; ties → earlier. **Rule B**: the last checkpoint whose monitor
  cap hits (ntok ≥510) ≤ 2 × BASE's + 5.

## Prediction
Metric: greedy accuracy on the full GSM8K test (n=1319), paired sign test vs BASE; cap hits = answers with ≥510 tokens.
- **E1** (replication): each seed's final checkpoint ≤ BASE − 3. Predicted PASS (plain collapsed 4/4).
- **E2** (oracle exists): each seed's best test checkpoint ≥ BASE + 3. Predicted PASS, peak at s80–s160.
- **E3 (main)**: each seed's Rule-A pick ≥ BASE + 2 with p < .05. Predicted PASS for ≥1 seed; ~50% for both.
- **E4**: Rule-A pick within 1.0 pt of that seed's best test checkpoint. Predicted FAIL for ≥1 seed (monitor is on
  contaminated train q, n≈400 labelled).
- **E5**: Rule-A pick has ≤ 60 test cap hits. Predicted PASS.
- **E6**: Rule-B pick ≥ BASE + 2 with p < .05, each seed. Predicted PASS for ≥1 seed.
- Exploratory: Spearman(test acc, monitor agreement) over each seed's checkpoints; margin at each checkpoint; gold
  monitor accuracy as an (excluded, label-using) alternative selector.
Validity: BASE test 68–72; parse ≥99%; each seed ≥240 steps.

## Run
`run.py 200` on Modal (expected ~175 min). CPU smoke (0.5B, HF) passed every phase incl. checkpoint saving; analyze.py ran on smoke output.

## Results (Modal L4, 179 min, $3.51; analysed #56) — confirmatory
Full GSM8K test n=1319, greedy. Validity: BASE 69.75 ✓, parsed 100% ✓, 274 steps/seed ✓. Monitor: 500 held-out train q,
423 with a self-vote label (BASE agreement 91.25; label-free). Cap hits = ntok ≥510.
| ckpt | P1 test (Δ, hits) | P1 monitor agree | P2 test (Δ, hits) | P2 monitor agree |
|---|---|---|---|---|
| BASE | 69.75 (16) | 91.25 | 69.75 (16) | 91.25 |
| s40 | 72.25 (+2.50 p=.035, 6) | 91.49 | **73.92 (+4.17 p=1.5e-4, 24)** | **91.96** |
| s80 | **74.91 (+5.16 p=2e-5, 51)** | **92.91** | 67.70 (−2.05, 107) | 84.16 |
| s120 | 65.81 (−3.94, 406) | 81.80 | 62.24 (−7.51, 379) | 81.09 |
| s160 | 57.70 (−12.05, 558) | 72.58 | 63.15 (−6.60, 385) | 80.38 |
| s200 | 60.20 (−9.55, 535) | 78.25 | 50.04 (−19.71, 666) | 67.85 |
| s240 | 50.42 (−19.33, 729) | 65.01 | 52.92 (−16.83, 638) | 71.63 |
| final 274 | 53.45 (−16.30, 662) | 67.38 | 53.15 (−16.60, 618) | 73.29 |
- **E1 PASS** (final −16.3/−16.6). **E2 PASS** (oracle +5.16/+4.17). **E3 PASS** both seeds (Rule-A pick +5.16 p=2e-5,
  +4.17 p=1.5e-4). **E4 PASS** (pick = oracle checkpoint in both seeds; predicted FAIL). **E5 PASS** (51/24 hits).
  **E6 PASS** (Rule B picks the same checkpoints).
- Exploratory: Spearman(test acc, monitor self-vote agreement) over checkpoints = 1.00 / 0.98; log-ratio margin at the
  picked checkpoints 1.6 / 1.0 (collapse begins as margin passes ~4–8). The good window is narrow and seed-dependent
  (P1 peaks at s80, P2 at s40 and is already −2 at s80), so a fixed step count would not work; 40-step granularity is coarse.
**Reading.** A label-free monitor (greedy agreement with the model's own CoT+PAL vote on 500 held-out train questions)
picks the best checkpoint exactly, turning a collapsing run (−16) into +4–5 greedy at full data. This is the first
recipe that is safe at full data without labels; it is what an iterated loop (M6) needs. Caveat: 2 seeds, one gen draw;
picks use 7 candidates (selection on monitor, not on test, so no test-set optimism beyond the usual reuse).


## Review 2026-12-06 (session #64): Spearman claim relabelled OVERSTATED
The 1.00/0.98 Spearman spans the collapse (5 of 8 checkpoints per seed at −4 to −20), so it mainly shows the monitor detects collapse. Within the good window the picks rest on ~1–3 items (P1 s40 vs BASE 91.49 vs 91.25 on 423). The monitor scores agreement with the strict extractor (`extract`, shared with the test scorer), so `####` placement artefacts can inflate the correlation. Practical value stands: 8 later stopped picks were all positive under strict scoring, but ~40–75% of those gains are format (scorer-audit, m5-vote10 L2).
