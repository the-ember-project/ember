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
0. **bbh-cotref (confirmatory, Kaggle `run.py 90`, queued #80).** Is the multi-task PAL model (gated2 G1–3) better than BASE's
   ordinary CoT (greedy, maj@7) on the same 12 held-out halves? H1 G ≥ CoT-G +5 macro, H2 G ≥ CoT maj@7, H3 CoT wins ≥3 tasks,
   H4 OUT-6 G ≥ CoT-G (pred. FAIL). Next: `python experiments/bbh-cotref/analyze.py`. This decides how the M3-breadth headline is worded.
1. **bbh-woltransfer (confirmatory, Modal `run.py 125`; run 1 #79 died on an orchestrator bug, fixed + requeued #80).** Which training task carries the web_of_lies transfer
   (8/8 multi-task models +, mean +10)? Boolean-only (B1–3) vs counting-only (C1–3) single-task PAL DPO, eval wol/navigate/logic3.
   H1 B wol ≥+6 (~50%), H2 B−C ≥+5 (~40%); validity B boolean ≥+4, C counting ≥+5. Next: `python experiments/bbh-woltransfer/analyze.py`.
   Then: write the multi-task label-free PAL model up as the M3-breadth headline (gated2: IN +21 on 6 tasks, no OUT harm, wol +10).
   Possible next: add navigate/wol-type tasks; a "BBH PAL-able average" vs BASE greedy and vs own vote as a public-benchmark number.
2. M6 line: unresolved, ~0–2 on counting (10 transitions, mean +1.8, sd 5.3, p=.09; bbh-diverse #75). Higher round-2
   temperature does nothing. Don't spend more GPU on it; decide wording at the 12-27 roadmap check (likely "not met: ≤+2").
3. Method (from #75): training-seed noise on n=125 is sd ~3–5 pts even with identical data. Compare protocols with ≥4 seeds
   per arm and a test over seed-level means; item-level pooled sign tests across chains overstate protocol effects.
4. Compute: Modal ~$6.2 left for December (woltransfer ≤$2.5 queued #79; resets Jan 1); Kaggle 1151/1440 min used at #79.
   Roadmap check + tidy due 12-27.

## Done recently (one line each; full record in the journal and READMEs)
- #80 woltransfer run 1 crashed (shadowed var, after smoke gen; $0.11); fixed, requeued; new tool self/tools/dryrun_flow.py; bbh-cotref built + queued.
- #79 bbh-gated2 H1 FAIL (W−G tracking +6.0, over-optimised margins 25–30), H2 PASS (narrow), H3 PASS (wol +9.5, 6/6), H4 PASS (−0.1);
  G arm IN +21 over 3 seeds, tracking +41 ≈ single-task → multi-task recipe works; bbh-gated's tracking shortfall was a draw.
- #78 bbh-gated H1 FAIL (IN +8.7/+17.1 < +18; shortfall all tracking), H2 PASS, H3 PASS (OUT +1.9/+3.4), H4 PASS (−2.0); wol +12.8 both seeds (expl.).
  votepred re-scored per review: under the train-half votegap formula navigate misses by +12 (trained above its label source).
- #77 bbh-votepred H1 PASS/PASS/FAIL (boolean −4.8, multistep 0.0, navigate +5.6 vs own vote), H2 FAIL (navigate +7.2), H3 PASS (+8.8).
- #76 bbh-bimodal (expl.): no parser gaps left; strategy bimodality (own strategy-vote > full vote) only on tracking of 12 tasks.
- #75 bbh-diverse H1 FAIL (distinct ×1.49, pass@11 +2.6), H2 FAIL, H3 FAIL (R2h=R2a); but the T=0.8 control R2a−R1 = +5.0
  vs bbh-iter3's −2.8 under identical code → seed noise dominates; all 10 transitions mean +1.8 p=.09.
- #74 bbh-iter3 H1 FAIL (R2−R1 mean −2.8, bbh-iter's +3.2/+5.6 did not replicate), H2 FAIL (R3−R2 +0.4), H3 PASS (|Rk−VOTE| 3.5);
  R1 +9.0 over BASE. Mechanism (expl.): round 1 collapses sample diversity, vote−greedy gap → ~1.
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
