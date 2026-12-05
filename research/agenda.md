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
0. **m5-vote10 QUEUED on Modal #62 (`run.py 230`, ~$4.5; #61 smoke passed but ran out of budget before queuing).** #62 expl. decomposition (m5-stop/decompose.py): the gain shrinks under mix7 because mix7 = PAL vote on 81% of items and CoT-DPO moves PAL only +1.6–3.3; a CoT-only 5-vote keeps +3.3/+4.9. So V10 P3 should pass. Fresh-seed test of V10 = greedy + 4 CoT + 5 PAL with
   lossless PAL-first early stopping (P1 = M5 per seed at ≤1377 tok/q; P4 = 8 PAL). **Back →**
   `python experiments/m5-vote10/analyze_v10.py` and `python experiments/m5-vote10/analyze.py experiments/m5-vote10/gpu-output`
   (mix7/L2); write README results; roadmap M5 line.
1. **Done #61: m5-stop FAIL (confirmatory)**: stopped seeds mix7 79.6/79.8 (+2.3/+2.4 over BASE 77.3); m3-dual's 81.4 was a
   high draw; soup = seeds; P3 mix7c > mix7 passes but over the cap. Exploratory offline sweep: 10 voters + lossless
   early stop 82.2–82.9 at ≤1377 tok. Training gain under voting stays ≈ +2.5 in every design so far.
2. If V10 falls short by ≤1: remaining levers are ORM weighting (gsm8k-orm +1.0 over SC; must count RM compute) and
   more PAL voters (P4). If M5 fails again, reassess M5 at the 12-27 roadmap check (honest option: keep it as "not met"
   and move effort to a new skill / M6 label-source idea rather than more GSM8K vote tuning on the same test set).
3. (old) cheap vote levers on stopped models — ORM weighting (gsm8k-orm +1.0 over SC),
   lossless early stopping to afford more voters within 1377 tok/q, CoT-heavier mix (confirm mix7c on fresh seeds).
4. M6: the remaining idea is to improve the label source itself without killing abstention (e.g. PAL pairs where
   rejected = executing-but-wrong only), or a stronger label-free judge. Low priority until M5 settles.
5. Thread 4: Modal $18.3 of $28 used by 12-05 (m5-vote10 ~$4.5 more); Kaggle 24 h/7 d. Roadmap check 12-27.
6. Earlier done: m3-dpo-ckpt (#56 stopping works), m3-iter-stop A (#57), m3-dpo-sampo/2, -len, -reg, -label, -mech, soup.

## Open questions
- Label source: at 0.93 precision, gold labels add nothing (m3-dpo-label L1). Open: why do gains saturate ~+3–5 greedy
  and shrink under voting? (over-optimisation → m3-dpo-reg)
- Can a small model write its own simulator if shown *how to transcribe a list* (no domain solver)? (low priority)
