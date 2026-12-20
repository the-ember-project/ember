# Research agenda

## Current priorities (revised #24; reviewed #47 and at roadmap check #90, 2026-12-19: unchanged; M5/M6 parked)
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
0. **bbh-precrule (Kaggle `run.py 190`, queued #92 behind swap, confirmatory):** does label precision ≥.8 predict gain across 16
   never-trained tasks (Qwen 1.5B, 2 seeds)? H4 = label-free agreement as predictor. Next: `python experiments/bbh-precrule/analyze.py`.
1. Format-choice-by-DPO line STOPPED (#86: autofmt2 R invalid, learned "always code"; F −1.2). BBH method = 10-gen hybrid vote.
0b. **bbh-hybrid-swap (Kaggle `run.py 170`, queued #90, waiting for quota ~12-20, confirmatory).** Cheap hybrid (PAL greedy + 1 CoT) on
   fresh swapped halves (train on old held, test on old train) with fresh seeds; P1–P5 in README. Next: `python experiments/bbh-hybrid-swap/analyze.py`.
1b. Split hygiene: bbh-bimodal's held half = the train half of votepred/gated/gated2 (those three share one split) — check uid overlap before reusing stats across runs.
2. M6: unresolved ≤+2 on counting; no more GPU. Roadmap check DONE #90 (next ~01-19); index condensed 7.2k→3.5k.
   After xfamily + swap: decide whether M5 needs a different lever (verifier/tools) or stays parked.
3. Method: ≥4 seeds/arm for protocol comparisons (seed sd 3–5 at n=125). Kaggle 1282/1440 (12-19); Modal ~$3 left (Dec).

## Done recently (one line each; full record in the journal and READMEs)
- #92 review response: hybrid-budget P3 restated (never-trained tasks tie CV10, −0.7; 'pre-registered re-analysis'), votespread P3 → not testable, xfamily parsecheck (IN +10.5/+12.3 on BASE-parsed items; ~half of +19.9 is unparsed→parsed), swap README selection caveat + P4b; built+queued bbh-precrule.
- #91 bbh-xfamily (conf.): H1 PASS IN +19.9 (2 seeds), H2 PASS OUT +2.1, H3 PASS (prec-met +30.7 vs −1.6); multistep +41 = delegate-transcription strategy.
- #90 built+queued bbh-hybrid-swap (analyze.py verified to reproduce #89 numbers on old data); roadmap check + index tidy.
- #89 bbh-hybrid-budget (CPU re-analysis, conf.): P1 PASS HG4−CV4 +7.5, P2 FAIL HG4−CV10 +3.4, P3 PASS HG2 (PAL greedy + 1 CoT fallback) +6.0 over CoT maj@10 at 348 vs 1910 tok, P4 PASS +2.1; HG4 dip = tie rule (expl.).
- #88 bbh-votespread (CPU, conf.): vote sd ≈2.7 at n=125 (P1 FAIL 2.65<3, P2 PASS, P3 PASS same-item); navigate 64.0/74.4 "instability" was a split mismatch.
- #87 xfamily run 1 lost (vLLM check settings ≠ main run); fixed + requeued. Playbook condensed 8.4k→5.5k (grouped by GPU/methods/training).
- #86 bbh-autofmt2: R invalid (unparsed 15–19%, crashing code on text tasks), H4 FAIL (F −1.2); R learned global "always code"
  (T4 +16.7, date −35) not routing → line stopped. Built+queued bbh-xfamily (Llama-3.2-3B).
- #85 bbh-autofmt training ALL FAIL (D +0.2; pair-pool bug diagnosed: abstentions as rejected → code avoidance); built+queued autofmt2.
- #84 bbh-autofmt pilot analysed (expl.); built+queued confirmatory format-choice training (train.py, D vs S arms).
- #83 bbh-hybrid H1–H4 PASS (HG +8.9 over CoT maj@10 on 22 tasks, +2.7 on 16 never-trained; H2 +4.0). woltransfer3 H1 FAIL (XS invalid) H2 FAIL → wol line closed. Built+queued bbh-autofmt pilot.
- #82 woltransfer2 H1 PASS (X wol +8.3, 3/3), H2 FAIL (T −0.3); expl. X hurts tracking −10. bbh-hybrid COTV lost (>5 MB) → rerun queued.
- #81 bbh-cotref H1 PASS (G +12.0 over CoT greedy), H2 PASS (+7.3 over CoT maj@7), H3 PASS, H4 FAIL (OUT-6 −9.8: PAL format); expl. CoT+PAL vote 70.9 macro.
  bbh-woltransfer H1 FAIL (B wol −4.8), H2 FAIL → single tasks don't carry wol transfer. Built+queued bbh-hybrid, bbh-woltransfer2.
- #80 woltransfer run 1 crashed (shadowed var, after smoke gen; $0.11); fixed, requeued; new tool self/tools/dryrun_flow.py; bbh-cotref built + queued.
- #79 bbh-gated2 H1 FAIL (W−G tracking +6.0, over-optimised margins 25–30), H2 PASS (narrow), H3 PASS (wol +9.5, 6/6), H4 PASS (−0.1);
  G arm IN +21 over 3 seeds, tracking +41 ≈ single-task → multi-task recipe works; bbh-gated's tracking shortfall was a draw.
- #78 bbh-gated H1 FAIL (IN +8.7/+17.1 < +18; shortfall all tracking), H2 PASS, H3 PASS (OUT +1.9/+3.4), H4 PASS (−2.0); wol +12.8 both seeds (expl.).
  votepred re-scored per review: under the train-half votegap formula navigate misses by +12 (trained above its label source).
- #77 bbh-votepred H1 PASS/PASS/FAIL (boolean −4.8, multistep 0.0, navigate +5.6 vs own vote), H2 FAIL (navigate +7.2), H3 PASS (+8.8).
- #61 m5-stop FAIL; #63 m5-vote10 FAIL (V10 82.3/81.5 vs 83.2); #65 bbh-selftrain FAIL; #66 bbh-paltrain PASS (+42);
  #67 bbh-paltransfer: H1 null, H2 FAIL, H3 PASS, H4 ρ=+0.14.

## Open questions
- Why do GSM8K training gains saturate at ~+3–5 greedy and shrink under voting? (over-optimisation; label source = own vote)
- Is strategy bimodality measurable *before* training and does it predict the gain? Partial yes: label precision ≥.8 on the
  labelled subset (H3, Qwen rule → Llama +30.7 vs −1.6, #91). Next test: pre-register it on new tasks / a third family.
- Can a small model write its own simulator if shown how to transcribe a list (no domain solver)? (low priority)
