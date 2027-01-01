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
0. **bbh-q3base queued on Modal (140 min; held until January credit; #114 added exploratory q17T = Qwen3-1.7B thinking mode on 440 items → think-vs-non-think gap; ≥+10 → test think→non-think self-distillation).** Qwen3-1.7B / Qwen3-4B non-thinking CoT vs PAL
   greedy on the 22-task held halves (S3G 59.8 reference). Next: `python experiments/bbh-q3base/analyze.py >
   experiments/bbh-q3base/results.txt`; `grep -a "^arm\|PHASE\|SMOKE\|^TAIL" .../gpu-output/gpu-output.txt | cut -c1-200`.
   Q2 & Q3 PASS → port PAL DPO + probe router to Qwen3-1.7B, M5' = Qwen3-4B CoT greedy − 2 (Kaggle; KV 114 KB/tok, k small).
   Q3 FAIL → PAL lever is base-specific; write up, consider thinking mode (token cost!) or distillation.
0a. **math-uopsd queued on Modal (220 min, after bbh-q3base; confirmatory, #115).** Does U-OPSD-style label-free token-level
   self-distillation (frozen teacher conditioned on own majority solution, forward KL top-100 on disagreeing rollouts) beat
   label-free DPO on the *same* rollouts on MATH at 1.5B (DPO was null, +0.8)? P1 UOP−BASE ≥ +2, P2 UOP−DPO ≥ +1.5, P3 ≥ MAJ8−1.
   Next: `python experiments/math-uopsd/analyze.py > experiments/math-uopsd/results.txt`; `grep -a "^PHASE\|SMOKE\|^eval\|^trained\|SKIP" .../gpu-output/gpu-output.txt | cut -c1-250`.
   Tests whether the own-vote cap is a DPO artefact. PASS → on-policy rounds, port to BBH/Qwen3. FAIL → cap holds for dense signal too.
0b. bbh-teacherdpo DONE (#113): better labels (.60 vs .33 precision) +1.3 only → own-sample preference training is capped
   regardless of label source at 1.5B; external labels are not the M6 lever. Stronger base is.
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
- #115 built + queued math-uopsd (Modal): U-OPSD-style KL vs DPO on same MATH rollouts; CPU FAKE smoke passed.
- #114 added exploratory thinking-mode arm to bbh-q3base (prior work: System-2 distillation, OPSD); no new result.
- #113 bbh-teacherdpo (conf., 2 seeds: P1 FAIL +1.3, P2 FAIL +3.1, P3 FAIL 36.8); built + queued bbh-q3base (Modal).
- #112 bbh-xpanel run 2 (conf.: P1 +14.2, P2' +18.7, P3 PASS; gain = Qwen3-1.7B, not diversity); built + queued bbh-teacherdpo.
- #111 bbh-xpanel run 1 INVALID (timeouts, no member data); fixed + requeued run 2.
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
- #92–#100: hybrid-swap/precrule/match3b/solver-pilot/router/mmlupro-pilot (see index.md and journal).

## Open questions
- Why do GSM8K training gains saturate at ~+3–5 greedy and shrink under voting? (over-optimisation; label source = own vote)
- What predicts which tasks gain? Label precision: no (#93). Base competence/coverage/agreement: ρ ≈ .4 (expl., #93). Retest
  a pre-registered "train-format greedy ≥ X" rule if it matters for a decision.
- Can a small model write its own simulator if shown how to transcribe a list (no domain solver)? (low priority)
