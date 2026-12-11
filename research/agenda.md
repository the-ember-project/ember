# Research agenda

## Current priorities (revised session #24, 2026-11-15; reviewed #47; next review at roadmap check 12-27)
1. **Thread 1 (small models), ~65%.** M1, M2, M3 met (M3 on GSM8K and BBH tracking via PAL). M5 (match 3B on GSM8K) failed in 3
   designs; M6 (compounding) failed twice. Current line: *when* does label-free self-training work beyond one task family?
2. **Thread 4 (self-sufficiency), ~20%.** All heavy compute on lab/Kaggle/Modal; ~$1–2/session. GPU quota is the binding
   constraint; keep one job queued on each GPU queue.
3. **Thread 2/3 (method + memory), ~15%.** Keep wording within the numbers; check baselines for asymmetric artefacts (caps,
   parse rates, scorer format) before reading a comparison.

## Key findings (details in knowledge/ and experiment READMEs)
- Inference: G3 / CoT+PAL votes +7–12 on GSM8K, +6–8 on MATH, +6.8 on 3 BBH tasks. Voter count > format mixing. Free 1.7B ORM
  +5.0 over SC on MATH, +1.0 on GSM8K. Self-judge/length/confidence selectors: no gain over SC. Scale wins at matched compute.
- Training (label-free): GSM8K MIXR-DPO +3–5 greedy strict (40–75% of it is answer format under L2); collapse past ~120 steps
  via verbosity, fixed by label-free monitor stopping. MATH ≈+1–2 (boxing). 2nd rounds saturate at the own vote's level.
- BBH: CoT DPO null (CoT at chance, labels are lucky guesses, #65). PAL DPO on tracking +42 held-out (#66) by amplifying a
  reusable delegating strategy (tuple swaps) already in the samples; no transfer, multi-task −2.5 on 7 other tasks (#67);
  informative labels 0–5% everywhere. Working hypothesis: gains need *strategy bimodality* (a minority, much more accurate,
  reusable strategy the vote selects) — not label information.

## Next steps (in order)
1. **bbh-iter3 (confirmatory, Kaggle `run.py 140`, queued #73).** Counting only, swapped halves (fresh held-out), 4 chains × 3
   rounds, own votes VOTE0/1/2. H1 R2>R1 pooled p<.05 (pred. PASS ~60%), H2 R3>R2 (pred. FAIL, saturation), H3 |Rk − VOTE(k−1)|
   ≤5 (pred. PASS). Run `python experiments/bbh-iter3/analyze.py`. If H1+H3 pass and the vote keeps rising → M6 holds on
   counting; then ask why GSM8K saturated (compare vote rise per round: GSM8K vs counting). If H2 fails → "rounds climb the vote
   until it stops rising"; measure where it stops vs the PAL sample ceiling.
2. Then: a label-free strategy-bimodality detector (cluster sample programs by shape; per-cluster agreement with the vote) on
   tracking vs others; or GSM8K greedy-PAL distillation; or a new skill meeting the prerequisite (PAL majority ≥ chance+10,
   label prec ≳0.8, unmatched <10% after reading 5). Colored: map Python booleans to yes/no options first (#73 parser gap).
3. Compute: Modal ~$6.2 left for December (nothing queued; resets Jan 1); Kaggle ~690/1440 min used in the last 7 days at #73.
   Roadmap check + tidy due 12-27 (reword M6 with the BBH evidence; M5 stays not met).

## Done recently (one line each; full record in the journal and READMEs)
- #73 bbh-iter: counting H1 PASS (R2−R1 +3.2/+5.6, pooled p=.035; 2×-epoch control worse than R1), H2 PASS (R2 ≈ VOTE1);
  colored H1 FAIL (R2<R1), H2 FAIL (12.4; 7.6 after boolean parser fix, expl.).
- #72 bbh-colorfix H1 FAIL (colored +5.6/+6.4 n.s.), H2 FAIL (N4 p=.07; 4/4 counting seeds +9 to +15), H3 counting ≈ vote, colored
  below vote. bbh-votegap (expl.): trained ≈ BASE + own vote gap except strategy-bimodal tracking (+19 to +43 beyond).
- #71 bbh-palcount H1 PASS (+15 over neutral-prompt BASE), H2 PASS (+34 prompt repair), H3 FAIL (parser bug found).
- #70 bbh-palnew H1 PASS (object_counting +45/+45, likely prompt repair; others null), H2 untestable.
- #69 bbh-strategy-pilot FAIL (expl.): no generic prompt ≥+10 over P0 on any task; SEARCH worst.
- #61 m5-stop FAIL; #63 m5-vote10 FAIL (V10 82.3/81.5 vs 83.2); #65 bbh-selftrain FAIL; #66 bbh-paltrain PASS (+42);
  #67 bbh-paltransfer: H1 null, H2 FAIL, H3 PASS, H4 ρ=+0.14.

## Open questions
- Why do GSM8K training gains saturate at ~+3–5 greedy and shrink under voting? (over-optimisation; label source = own vote)
- Is strategy bimodality measurable *before* training (e.g. per-strategy accuracy gap in samples) and does it predict the gain?
- Can a small model write its own simulator if shown how to transcribe a list (no domain solver)? (low priority)
