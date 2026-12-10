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
1. **bbh-iter (confirmatory, Kaggle `run.py 150`, queued #72).** 2 label-free rounds on counting (N prompt) and colored (P0, fixed
   parser), 2 chains each, with a step-matched 1-round control L and R1's own held vote VOTE1. H1 (M6 on BBH): R2 ≥ R1+1 and ≥ L+1
   in both chains (pred. counting FAIL, colored coin flip). H2 (vote-ceiling rule from bbh-votegap): mean |R2 − VOTE1| ≤ 6 (pred.
   PASS). Run `python experiments/bbh-iter/analyze.py`. If H2 passes → the rule "label-free DPO distils the own vote" holds across
   rounds; the only route past the vote is strategy bimodality (tracking). Then: (a) a label-free bimodality detector (cluster
   sample programs by shape; per-cluster agreement with the vote) tested on tracking vs others; or (b) roadmap M6 → reword.
2. Fallbacks: GSM8K greedy-PAL distillation (m3-dual D1 +4.2 greedy PAL); a new skill meeting the prerequisite (PAL majority ≥
   chance+10, label prec ≳0.8, unmatched <10% after reading 5).
3. Compute: Modal ~$6.2 left for December (nothing queued; resets Jan 1); Kaggle ~600/1440 min used in the last 7 days at #72.
   Roadmap check + tidy due 12-27 (reword M6 with the BBH evidence; M5 stays not met).

## Done recently (one line each; full record in the journal and READMEs)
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
