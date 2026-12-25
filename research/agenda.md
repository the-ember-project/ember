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
0. **M5-BBH CLOSED: met marginally (bbh-router #98, conf.).** Router 58.1 vs 3B 59.8 (−1.7, bar −2; one seed −2.1; CI
   [−3.7,+0.3]) at 4.2× tokens; R1–R3 PASS. Remaining gap = logic/language tasks where 1.5B's own vote is far below 3B.
   **Generality test:** MMLU-Pro no lever (#100, knowledge-bound). **Reasoning Gym: rg-pilot E1–E4 PASS (#101, expl.)**
   — PAL 47.8 vs CoT 12–15 at 1.5B, 3B CoT 31.8. **rg-recipe run 1 incomplete (#102):** GPU-1 lane OOMed (orphan vLLM
   EngineCore after `os._exit`); have LF1 50.9 / VER 59.7 PAL greedy, no BASE. **Run 2 queued on Kaggle (140 min)**: missing
   phases only (BASE 1.5B, 3B, LF2), killpg fix. Next: merge `run1-output/out` + `gpu-output/out` into /tmp/m, then
   `python experiments/rg-recipe/analyze.py /tmp/m` → results.txt; check QHASH = 7735cf22f6, compare run-2 gen_stats with
   run 1's, validity, then H1–H4 as pre-registered. Expl. hint: train-split BASE 51.0 → H1 likely FAIL, H2a PASS → label
   quality (precision .67) is the bottleneck → next: execution-consistency / higher-agreement labels (MINV 7/9) pilot.
1. Possible improvement after bbh-router: per-task pair cap (job B dilution: IN6 −5.7 when 22 tasks share 960 pairs).
2. M5 GSM8K parked; M6 parked (≤+2). Roadmap check next ~01-19. Modal ~$2.5 left Dec; resets Jan 1. Kaggle 1331/1440 used.
3. Low priority: colored-objects digit→number-word mapping missing in xfamily pipeline (all arms equal).
4. Method: ≥4 seeds/arm for protocol comparisons. Split hygiene: votepred/gated/gated2/hybrid share one split; bbh-bimodal's
   held half = their train half = swap's eval half. Never queue two GPU jobs writing the same folder's gpu-output/ (job B
   wiped job A's output in match3b; restored from git — `git clone --filter=blob:none` of the repo works from commands).

## Done recently (one line each; full record in the journal and READMEs)
- #102 rg-recipe run 1 diagnosed (orphan EngineCore → GPU-1 OOM; LF1 50.9, VER 59.7, no BASE); fixed + queued run 2.
- #101 rg-pilot analysed (expl., E1–E4 PASS, CoT-parse caveat); built + queued rg-recipe (Kaggle, confirmatory).
- #100 mmlupro-pilot analysed (expl.: no lever on MMLU-Pro); built + queued rg-pilot (Modal).
- #99 built + queued mmlupro-pilot (Modal, exploratory).
- #98 bbh-router (conf.): R1 PASS (−1.7 vs 3B, marginal), R2 PASS (+2.5), R3 PASS (18/22). Expl.: 20–40 probe items fix route.
- #97 bbh-solver-pilot (expl.): Q1–Q3 FAIL, solver lever dropped. bbh-router-expl (expl.): label-free router 58.2 vs 3B 59.1. Queued bbh-router (Kaggle 190) + bbh-router-3b (Modal 30).
- #96 built + queued bbh-solver-pilot (Modal, exploratory, 50 min): 1.5B PAL ± generic `solve()` helper (+ itertools-demo control D, CoT C) on 6 logic tasks, swap train halves. Next: `python experiments/bbh-solver-pilot/analyze.py`; if Q1 PASS (H−P ≥+10 on ≥3 tasks) pre-register helper-format label-free DPO (pair cap per task).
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
