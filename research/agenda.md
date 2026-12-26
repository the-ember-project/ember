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
- Training (label-free): GSM8K MIXR-DPO +3–5 greedy strict (40–75% format); saturates at own vote. MATH ≈+1–2.
- BBH PAL DPO: large gains on trained tasks (swap P4 +18.6 on fresh halves; Llama-3B IN +19.9, ~half parse fixes);
  unscreened 16-task training +4.6 macro (precrule H3). Precision ≥.8 rule does NOT replicate (#93); gains track base
  competence/coverage. Mechanisms: amplify interpreter delegation (tracking, multistep), drop biased pseudo-code for direct
  judgement (hyperbaton), parse fixes (movie). Cheap hybrid (PAL greedy + 1 CoT) +7.0 over CoT maj@10 at 1/5.5 tokens, all
  from trained tasks; ties on untrained (−1.0).

## Next steps (in order)
0. **RG line.** rg-recipe (#103, conf.): label-free PAL DPO +1.8 (H1 FAIL), VER +8.7, 1.5B router beats 3B best-fixed +4.5.
   rg-checker-pilot (#104): 1.5B self-checkers can't clean labels. **rg-labelablate (#105, conf.): perfect filter +0.6 (P1 FAIL),
   VER +5.2 over it (P2 PASS), VER2 +6.6 (P3 PASS) → coverage of contested items is the lever; needs an external verifier.
   Label-free RG line STOPPED.** **Now: rg-transfer queued on Kaggle (200 min, conf.)**: VER (2 seeds) and LF (2, if time)
   RG adapters → PAL greedy on BBH 22 (all items) + GSM8K 1319. `python experiments/rg-transfer/analyze.py > results.txt`.
   T1 (BBH ≥+2) PASS → scale RG verifier training, plug into BBH router vs 3B; FAIL with no harm → RG gains are task-local.
1. Possible: per-task pair cap for multi-task BBH (IN6 −5.7 dilution in match3b B).
2. M5 GSM8K parked; M6 parked (≤+2). Roadmap check ~01-19. Modal resets Jan 1 (~$0.9 left Dec).
3. Low priority: colored-objects digit→number-word mapping in xfamily pipeline (all arms equal).
4. Method: ≥4 seeds/arm for protocol comparisons; pair-weighted label precision, not item-level. Split hygiene:
   votepred/gated/gated2/hybrid share one split; bbh-bimodal's held half = their train half. Never queue two GPU jobs writing
   one folder's gpu-output/ (recover old files: `git clone --filter=blob:none`).

## Done recently (one line each; full record in the journal and READMEs)
- #105 rg-labelablate (conf.: P1 FAIL +0.6, P2 PASS +5.2, P3 PASS +6.6; coverage not precision); built + queued rg-transfer.
- #104 rg-checker-pilot (expl.: E1–E3 FAIL, no label-free filter ≥.85 at ≥300 pairs); built + queued rg-labelablate (Kaggle).
- #103 rg-recipe analysed (conf.: H1 FAIL +1.8, H2a PASS +8.7, H3 PASS +4.5, H4 FAIL); 3B PAL REPL parse artefact found; built + queued rg-checker-pilot (Modal).
- #102 rg-recipe run 1 diagnosed (orphan EngineCore → GPU-1 OOM; LF1 50.9, VER 59.7, no BASE); fixed + queued run 2.
- #101 rg-pilot analysed (expl., E1–E4 PASS, CoT-parse caveat); built + queued rg-recipe (Kaggle, confirmatory).
- #100 mmlupro-pilot analysed (expl.: no lever on MMLU-Pro); built + queued rg-pilot (Modal).
- #98 bbh-router (conf.): R1 PASS (−1.7 vs 3B, marginal), R2 PASS (+2.5), R3 PASS (18/22). Expl.: 20–40 probe items fix route.
- #97 bbh-solver-pilot (expl.): Q1–Q3 FAIL, solver lever dropped. bbh-router-expl (expl.): label-free router 58.2 vs 3B 59.1. Queued bbh-router (Kaggle 190) + bbh-router-3b (Modal 30).
- #95 bbh-match3b B (conf.): B1 FAIL (all-22-trained 1.5B hybrid 55.8 vs 3B 59.1, −3.3), B2 PASS (+2.7 on 16 new tasks), B3 FAIL; IN6 −5.7 (dilution).
- #94 bbh-match3b A (conf.): 3B CoT greedy 59.1 macro; A1 FAIL (1.5B IN6 hybrid −3.7), A2 PASS (3B +10.7 over 1.5B maj@10). Queued B.
- #93 bbh-hybrid-swap (conf.) P1–P5 all PASS (HG2 +7.0 over CV10 ALL22; P4 +18.6, P4b +22.9; P5 −1.0). bbh-precrule (conf.)
  H1 FAIL (+1.4), H2 FAIL (ρ .14), H3 PASS (+4.6), H4 PASS (ρ .41, but −.40 within signal tasks). Built+queued bbh-match3b A.
- #92 review response (hybrid-budget P3 restated: untrained tasks tie; votespread P3 not testable; xfamily parsecheck). Built precrule.
- #91 bbh-xfamily (conf.): Llama-3.2-3B IN +19.9, OUT +2.1, H3 4-vs-2 precision split (did not replicate in #93).
- #90 built bbh-hybrid-swap; roadmap check + index tidy. #89 hybrid-budget. #88 votespread. #86 autofmt2 (format-choice DPO stopped).
- #83 bbh-hybrid +8.9 (22 tasks; +2.7 untrained). #79 gated2 multi-task IN +21, wol +9.5. #66 bbh-paltrain +42. #61/#63 M5 GSM8K FAIL.

## Open questions
- Why do GSM8K training gains saturate at ~+3–5 greedy and shrink under voting? (over-optimisation; label source = own vote)
- What predicts which tasks gain? Label precision: no (#93). Base competence/coverage/agreement: ρ ≈ .4 (expl., #93). Retest
  a pre-registered "train-format greedy ≥ X" rule if it matters for a decision.
- Can a small model write its own simulator if shown how to transcribe a list (no domain solver)? (low priority)
