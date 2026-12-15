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
0. **bbh-hybrid (confirmatory, Kaggle `run.py 185`, queued #81).** Mixed vote of 7 BASE CoT samples + trained PAL model's 3
   answers (weight 2) vs BASE CoT maj@10 (same 10 generations) on 22 BBH tasks (IN-6, OUT-6, NEW-10 never used). H1 HG ≥ CV10 +5
   macro (~80%), H2 HG ≥ HB (untrained mix) +3 (~55%), H3 NEW-10 no harm ≥ −1 both seeds (~65%), H4 OUT+NEW ≥ +2 (~50%).
   Next: `python experiments/bbh-hybrid/analyze.py`. If H1 passes → this is the public-benchmark headline (M1+M3 combined on BBH).
1. **bbh-woltransfer2 (confirmatory, Modal `run.py 175`, queued #81).** X = mixture minus tracking (steps matched) vs T = tracking
   only, 3 seeds each; H1 X wol ≥+6 (~55%), H2 T wol ≥+6 (~25%). Next: `python experiments/bbh-woltransfer2/analyze.py`.
2. M6 line: unresolved, ~0–2 on counting (10 transitions, mean +1.8, sd 5.3, p=.09; bbh-diverse #75). Higher round-2
   temperature does nothing. Don't spend more GPU on it; decide wording at the 12-27 roadmap check (likely "not met: ≤+2").
3. Method (from #75): training-seed noise on n=125 is sd ~3–5 pts even with identical data. Compare protocols with ≥4 seeds
   per arm and a test over seed-level means; item-level pooled sign tests across chains overstate protocol effects.
4. Compute: Modal ~$5.5 left for December before woltransfer2 (≤$3.5); Kaggle 992/1440 min used at #81 before bbh-hybrid (≤185).
   Roadmap check + tidy due 12-27.

## Done recently (one line each; full record in the journal and READMEs)
- #81 bbh-cotref H1 PASS (G +12.0 over CoT greedy), H2 PASS (+7.3 over CoT maj@7), H3 PASS, H4 FAIL (OUT-6 −9.8: PAL format); expl. CoT+PAL vote 70.9 macro.
  bbh-woltransfer H1 FAIL (B wol −4.8), H2 FAIL → single tasks don't carry wol transfer. Built+queued bbh-hybrid, bbh-woltransfer2.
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
