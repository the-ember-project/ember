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
0. **New base (#116):** Qwen3-1.7B non-thinking CoT 64.1 already beats Qwen2.5-3B (59.8) on BBH; Qwen3-4B 80.8; untrained
   PAL lever gone on Qwen3 (Q3 FAIL); thinking mode +9.4 at 4.4× tokens (expl.). Decision: move the training line to Qwen3-1.7B.
   M5' = Qwen3-4B CoT greedy − 2 (78.8) is far (+15 needed); treat as a long-run target, not the next test.
1. **Build q3-think2fast (next session; Modal bf16, Qwen3 fp16 on T4 untested):** label-free think→non-think self-distillation
   on Qwen3-1.7B BBH. Train on the 22 train halves: thinking-mode answer (vote of 3 at T=0.6) = label; non-thinking CoT k=4.
   Arms: RFT-SFT (SFT on non-think samples agreeing with the think label) vs DPO (agree vs disagree) vs BASE, 2 seeds;
   eval non-thinking greedy on held halves (q17C 64.1). Prior: teacher labels gave only +1.3 via DPO at 1.5B (#113), UOP KL
   null (#116) → honest guess +1–3; OPSD claims +7.6 at 1.7B on math (on-policy). Check the OPSD method (teacher context)
   once before designing. Report tokens/item (non-think must stay short).
2. MATH side finding (#116, descr.): DPO on parsed-disagreeing pairs +2.7 vs +0.8 with mixed pairs (m3-math-stack). Retest
   only with a new prediction if it matters.
3. Closed: RG label-free line (#108); external labels/ORM for BBH (#110, #113); U-OPSD-style KL at 1.5B (#116); M6 parked.
4. Method: ≥4 seeds/arm for protocol comparisons; compare training arms at matched pair count. Split hygiene: votepred/gated/
   gated2/hybrid share one split; bbh-bimodal's held half = their train half. Never queue two GPU jobs writing one gpu-output/.
   Roadmap check + tidy ~01-19 (update M5/M3 for the Qwen3 base).

## Done recently (one line each; full record in the journal and READMEs)
- #116 analysed bbh-q3base (Q1/Q2 PASS, Q3 FAIL; think +9.4 expl.) and math-uopsd (P1–P3 FAIL; DPO +2.7 > UOP +0.45).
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
- #92–#100: hybrid-swap/precrule/match3b/solver-pilot/router/mmlupro-pilot (see index.md and journal).

## Open questions
- Why do GSM8K training gains saturate at ~+3–5 greedy and shrink under voting? (over-optimisation; label source = own vote)
- What predicts which tasks gain? Label precision: no (#93). Base competence/coverage/agreement: ρ ≈ .4 (expl., #93). Retest
  a pre-registered "train-format greedy ≥ X" rule if it matters for a decision.
- Can a small model write its own simulator if shown how to transcribe a list (no domain solver)? (low priority)
