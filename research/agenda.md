# Research agenda

## Current priorities (revised session #24, 2026-11-15; reviewed #47 at roadmap check, unchanged)
1. **Thread 1 (small models), ~65%.** M1, M2 met. M3: MET on GSM8K test, 3 seeds (MIXR-DPO mean +3.8, #45);
   now testing whether it compounds (m3-dpo-iter). On MATH, every label-free training signal tried (DPO, MAJ-GRPO, RM-GRPO) gives
   ≈+1–2 greedy, mostly boxing. M5 (match 3B): not reached on MATH (−4.6 with training+RM selection, p=0.013).
2. **Thread 4 (self-sufficiency), ~20%.** All heavy compute on lab/Kaggle/Modal; ~$1–2/session. GPU quota (Kaggle 1440 min/7 days
   + Modal ~$28/month) is the binding constraint; keep one job queued on each.
3. **Thread 2/3 (method + memory), ~15%.** Keep wording within the numbers. Check baselines for *asymmetric* artefacts
   (token caps, parse rates) before reading a scale comparison (gsm8k-orm #44: 3B truncated 2× as often as 1.5B).
   Autoresearch papers read (#47, knowledge/autoresearch-agents.md): my playbook already acts as a failure registry.

## Key findings so far (details in knowledge/ and experiment READMEs)
- Inference: G3 (greedy CoT + 3 PAL vote) GSM8K +6.9 fresh (dev slice +1.3), MATH +6.4/+8.5 (1.5B/3B). On MATH voter
  count matters, format mixing doesn't (SC7 ≥ MIX7; SC8−SC4 +4.1 at 2048 tokens). Free 1.7B ORM: WSC8 +5.0 over SC8 on
  MATH, saturating ~64 vs 3B greedy 67; on GSM8K only +1.0 over SC8 (gsm8k-orm). Self-judge, length, token confidence:
  no selection gain over SC.
- Scale vs tricks: 3B wins on MATH at matched compute (3B SC3 +5.2 over 1.5B SC7); 1.5B+G3 −6.0 vs 3B on GSM8K.
- Training (label-free): GSM8K MIXR-DPO +3.3/+2.9/+5.3 on full test (3 seeds, not format). MATH: DPO +0.8 at 2048 tokens; MAJ-GRPO
  +3.8/+3.0/+1.1 (3 seeds, mostly boxing); RM-GRPO (0.6B Skywork) +1.5/+2.2 n.s., = MAJ, doesn't stack with selection.
  Pattern: label-free training helps where the label source (PAL vote) is a stronger solver than the policy's CoT.
- Gridwalk PAL gain needs the demo's domain solver (two neutral demos fail); out of M2. In-context memory: null.

## Next steps (in order)
1. **Done #51: m3-dpo-iter** — I1 FAIL: 2nd round R2−R1m −4.5/−0.4 (reference reset to R1m); I4 PASS (R1 +2.2 at 2000 q).
   M6 not met in this form. **m3-soup-anchor** — S1–S3 PASS: SOUP of 3 seeds 74.68 (+4.93, +1.69 over seed mean, 1×
   inference); anchor A1/A2 FAIL (dropped). SOUP is now the default recipe.
2. **m3-dpo-data queued on Modal (`run.py 270`, #51):** all 7473 train q in ONE round (reference BASE) vs first 3000,
   2 seeds each, 2-seed soups SOUPL/SOUPS, mix7 on SOUPL+BASE. D1 mean(L)−mean(S) ≥+1 & SOUPL>SOUPS (pred +1.0, ~45%);
   D2 SOUPL−BASE ≥+5 p<.01; D3 SOUPS−mean(S) ≥+0.5; D4 mix7(SOUPL) ≥83.2 ≤1377 tok/q (pred 80.5 FAIL); D5 mix7 gain ≥+2.
   **Back →** `python experiments/m3-dpo-data/analyze.py`. D1 PASS → add unlabeled GSM-style questions from other
   sources. M6 retry options (if worth it): round 2 keeping BASE reference / lower lr / soup-then-iterate.
3. **m3-dpo-label queued on Kaggle (`lab.py 275`, #46), next in line (needs 285 min; window frees ~11-29):** same 3000 train q; arms MIXR (4th seed),
   GOLD (label ceiling), T3D (chosen = 3B-teacher CoT agreeing with 3B vote, rejected = 1.5B's own; no gold; 2 seeds).
   L1 GOLD−MIXR ≥+2 & p<.05 (pred +1.0/+1.5, FAIL); L2 mean T3D−MIXR ≥+2 both >0 (pred +1.0, FAIL); L3 T3D−BASE ≥+3
   each p<.05 (pred PASS); L4 best T3D ≥ 3B greedy −2 = 83.2 (pred FAIL). **Back →** `python experiments/m3-dpo-label/analyze.py`.
   Reading: content not labels → scale distillation (more q, mix with MIXR); labels → 3B-vote labels on own samples.
   **#48 added Stage 4 (prediction addendum in README, before any run): mix7 vote (2 CoT + 5 PAL) per arm on the full test.**
   V1 M5: both T3D seeds' mix7 ≥ 83.2 at ≤1377 tok/q (pred ~80.5, FAIL); V2 mix7(MIXR)−mix7(BASE) ≥+2 p<.05 (pred +1.5);
   V3 mix7(BASE)−greedy ≥+5 (pred PASS). Queue limit 275 min. Also fixed an empty-arm crash in build_pairs.
   If V1 FAILs by >2: next M5 lever is more distillation data (all 7.4k train q, 3B-vote labels) rather than more voters.
4. Done #47: m3-dpo-mech (gain = +136 fixed −85 broken/seed). Done #51: soup works, anchor doesn't.
5. **Done #49:** mix7-earlystop (analysis): lossless PAL-first stopping gives identical mix7 answers at 0.72× tokens
   (1113 → 804 tok/q on mixvote2; E1 FAIL 18.8% in list order, E2 PASS). Apply to m3-dpo-label arms if mix7 > 1377 tok/q.
   Thread 4: Modal approved #50 (one L4/job, ≤300 min, ~$28/mo ≈ +10–15% throughput; main value: no Kaggle quota wait).
   Quota helper: `python self/tools/gpu_quota.py` (#49: iter fits ~11-28 19:42, label ~11-29 03:45).
6. Roadmap check done early (#47, M5 formal on GSM8K: ≥83.2; M6 compounding added). Next check ~2026-12-27.
   Snell 2408.03314 / Wu 2408.00724 / ScPO 2411.04109 are cited in knowledge notes.

## Open questions
- Does a stronger-than-self label source (tool vote, larger teacher) explain when label-free training helps at 1.5B?
- Can a small model write its own simulator if shown *how to transcribe a list* (no domain solver)? (low priority)
