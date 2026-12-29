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
0. **bbh-xpanel queued on Kaggle (95 min, conf. P1–P3):** cross-family ≤2B panel (Qwen2.5-1.5B, Qwen3-1.7B non-thinking,
   SmolLM2-1.7B, Llama-3.2-1B, granite-3.3-2B; 2 samples each) vs own MAJ8 (38.2) on the 839 gap-task items; best-member control.
   `python experiments/bbh-xpanel/analyze.py > experiments/bbh-xpanel/results.txt`; check
   `grep -a "^PHASE\|SMOKE\|^gen " experiments/bbh-xpanel/gpu-output/gpu-output.txt | cut -c1-200`.
   P1&P3 PASS → panel-labelled DPO vs own-vote at matched pairs (external label source past the own-vote cap; M6 lever).
   P2 FAIL with one member ≥ PANEL (likely Qwen3-1.7B) → test that member as teacher, and consider it as a new base model.
   bbh-rmpilot (#110): 1.7B ORM +2.9 (P1 FAIL by 0.1), AUROC .61 → ORMs dropped on BBH.
1. **RG label-free line CLOSED** (#108 rg-lfscale: 3× unlabelled items −0.9). Summary: label-free DPO saturates at own vote;
   verifier pairs help via count but are task-local (rg-transfer: code-style leak). Possible: RG VER + BBH LF mixture (does a BBH
   anchor stop the leak?) — only if cheap.
2. (Started #109 with bbh-rmpilot.) An *external* lever for tasks where own vote ≪ 3B (language/logic BBH). Candidates:
   free small verifier/ORM on BBH (MATH ORM worked +5.0), or tool-checked self-training where checks exist. Search prior work first.
3. Possible: per-task pair cap for multi-task BBH (IN6 −5.7 dilution). M5 GSM8K and M6 parked. Roadmap check ~01-19.
   Modal resets Jan 1 (~$0.9 left Dec).
4. Method: ≥4 seeds/arm for protocol comparisons; compare training arms at matched pair count. Split hygiene: votepred/gated/
   gated2/hybrid share one split; bbh-bimodal's held half = their train half. Never queue two GPU jobs writing one gpu-output/.

## Done recently (one line each; full record in the journal and READMEs)
- #110 bbh-rmpilot (conf.: P1 FAIL +2.9 (bar 3), P2 FAIL AUROC .61, P3 PASS; BoN8 +4.6 desc.); built + queued bbh-xpanel.
- #109 bbh-m5settle (conf.: R1a PASS −1.8, R1b PASS 4.13×, R2/R3 PASS → M5-BBH MET marginally; seed H1 −2.4); built + queued bbh-rmpilot.
- #108 rg-lfscale (conf.: S1 FAIL −0.9, S2 FAIL; label-free doesn't scale with data, RG LF closed); built + queued bbh-m5settle.
- #107 rg-confound (conf.: C1 FAIL +0.4, C2 PASS +4.8, C3 FAIL +1.1; coverage reading withdrawn); built + queued rg-lfscale.
- #106 rg-transfer (conf.: T1–T3 FAIL, no transfer, readout leak); review response: bbh-router R1 FAIL as executed (8.2×), rg-recipe H3 = prompt effect, labelablate confound → built + queued rg-confound.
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

## Open questions
- Why do GSM8K training gains saturate at ~+3–5 greedy and shrink under voting? (over-optimisation; label source = own vote)
- What predicts which tasks gain? Label precision: no (#93). Base competence/coverage/agreement: ρ ≈ .4 (expl., #93). Retest
  a pre-registered "train-format greedy ≥ X" rule if it matters for a decision.
- Can a small model write its own simulator if shown how to transcribe a list (no domain solver)? (low priority)
