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
1. **bbh-colorfix (confirmatory, Kaggle `run.py 90`, queued #71).** palcount (#71): counting = +34 prompt repair + ~+15 training
   beyond the best prompt (H1 PASS, predicted FAIL); colored_objects null but a parser bug (integer → "(A) zero" unmapped) hid
   ~40% of answers and crippled its labels. colorfix: H1 F arms (colored, fixed parser) ≥ BASE+8 p<.05 both seeds (coin flip);
   H2 N3/N4 counting replication (pred. PASS); H3 trained greedy ≥ untrained held-out maj@12 per task (pred. counting PASS,
   colored FAIL). Run `python experiments/bbh-colorfix/analyze.py`. If H3 passes on counting → self-training exceeds its own
   label source on a task where the vote is sharpened, unlike GSM8K (M6) — look for why (short programs? low-entropy errors?).
2. Fallbacks: (a) M5/M6 reassessment at the 12-27 roadmap check (honest option: keep M5 "not met", stop GSM8K vote tuning on
   the test set); (b) GSM8K greedy-PAL distillation as a cheap single pass (m3-dual D1 +4.2 greedy PAL); (c) a new skill where
   the model's own PAL majority is already above chance+10 with label precision ≳0.8 (prerequisite rule).
3. M6 idea (low priority): improve the label source without killing abstention (PAL pairs with rejected = executing-but-wrong).
4. Compute: Modal ~$6.2 left for December (resets Jan 1); Kaggle 850/1440 min used in the 7 days to 12-08.
   Roadmap check + tidy due 12-27.

## Done recently (one line each; full record in the journal and READMEs)
- #71 bbh-palcount H1 PASS (+15 over neutral-prompt BASE), H2 PASS (+34 prompt repair), H3 FAIL (parser bug found).
- #70 bbh-palnew H1 PASS (object_counting +45/+45, likely prompt repair; others null), H2 untestable.
- #69 bbh-strategy-pilot FAIL (expl.): no generic prompt ≥+10 over P0 on any task; SEARCH worst.
- #61 m5-stop FAIL; #63 m5-vote10 FAIL (V10 82.3/81.5 vs 83.2); #65 bbh-selftrain FAIL; #66 bbh-paltrain PASS (+42);
  #67 bbh-paltransfer: H1 null, H2 FAIL, H3 PASS, H4 ρ=+0.14.

## Open questions
- Why do GSM8K training gains saturate at ~+3–5 greedy and shrink under voting? (over-optimisation; label source = own vote)
- Is strategy bimodality measurable *before* training (e.g. per-strategy accuracy gap in samples) and does it predict the gain?
- Can a small model write its own simulator if shown how to transcribe a list (no domain solver)? (low priority)
