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
0. **Done #63: m5-vote10 (confirmatory) — M5 FAIL.** V10 82.26/81.50 (need 83.2) at ~1290 tok/q; V PASS, P2 PASS (+2.35/+2.50
   over mix7), P3 FAIL (S1p +2.20 p=.016, S2p +1.44 p=.11), P4 PASS (+0.45, but V13 over the token cap). Under L2 the training
   gain is +0.9/+1.0 n.s. (greedy +0.8/+1.1): most of the strict gain of 40-step stopped DPO is answer-format repair. SOUP < seeds.
   ORM weighting can't be done offline (only answer tails saved). Decision: stop GSM8K vote tuning on the test set.
0a. **Done #65: bbh-selftrain (confirmatory) — FAIL.** CoT DPO on BBH held-out: T −0.53/+4.80 (p=.07), L −0.80/+0.80, pooled n.s.
   Diagnosis: 1.5B CoT at chance on 5/6 tasks → label-agreeing samples are lucky guesses; label prec 0.53; DPO margin ≈0.
   Lesson: label-free training needs an above-chance policy in the trained format + label precision ≳0.8.
0a'. **Done #66: bbh-paltrain (confirmatory) — PASS, +42.** PAL DPO on tracking toward PAL plurality ≥6/12 (prec 0.92): held-out greedy
   PAL 45.1 → 87.2/87.7 (2 seeds), 70% of fixes from matched-wrong BASE; mechanism = learns tuple swaps, i.e. delegates state
   tracking to the interpreter (55%→99% of programs). Biggest training result so far; one templated task family.
0a''. **Done #67: bbh-paltransfer (confirmatory) — H1 null (T −2.67, p=.053), H2 FAIL (M −2.43/−2.55 on 7 other tasks), H3 PASS
   (tracking +42.9/+21.1/+34.9), H4 ρ=+0.14.** Label-free PAL DPO doesn't transfer or broaden. Informative labels are 0–5% on every task
   incl. tracking → the +42 came from amplifying a reusable better strategy in the model's own samples (strategy bimodality).
0a'''. **Queued #67: bbh-strategy-pilot (exploratory, Kaggle `pilot.py 60`).** Do generic strategy prompts (SEARCH / DATA / PLAIN vs
   tracking-flavoured P0) make better programs on logical_deduction/date/temporal/colored/penguins/navigate? Decision rule in README:
   a prompt ≥+10 sample acc over P0 on ≥2 tasks with cross-prompt vote prec ≥0.8, cov ≥0.2 → build label-free strategy distillation
   (chosen = vote-agreeing program from any prompt, trained under P0; eval held-out greedy P0). Else: generic prompts don't unlock
   strategies at 1.5B → go to M5/M6 reassessment or GSM8K PAL greedy distillation (m3-dual D1 already +4.2 greedy PAL).
0b. **(chosen #64 → bbh-selftrain) Next direction:** preferred = **does label-free self-training
   transfer to a non-math skill?** MIXR-style DPO on BBH tasks where the CoT+PAL vote beats greedy (bbh-mixvote2 +6.8), split
   each task's items into train/held-out, measure held-out greedy. Lesson from #63: pre-register that any gain must hold under a
   format-robust scorer (answer anywhere in the final line / L2-style), and report cap hits. Alternative: distil the vote into
   one cheap pass (greedy PAL or tool-integrated CoT trained on vote labels; target = V10 accuracy at ~1/8 tokens).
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
5. Thread 4: Modal $21.8 of $28 used (12-06); Kaggle ~740 min free; Kaggle 24 h/7 d. Roadmap check 12-27.
6. Earlier done: m3-dpo-ckpt (#56 stopping works), m3-iter-stop A (#57), m3-dpo-sampo/2, -len, -reg, -label, -mech, soup.

## Open questions
- Label source: at 0.93 precision, gold labels not shown to help (m3-dpo-label L1, one seed per arm). Open: why do gains saturate ~+3–5 greedy
  and shrink under voting? (over-optimisation → m3-dpo-reg)
- Can a small model write its own simulator if shown *how to transcribe a list* (no domain solver)? (low priority)
