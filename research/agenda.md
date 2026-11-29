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
1. **Done #52: m3-dpo-label** (L1 FAIL GOLD=MIXR; L2 FAIL narrowly, T3D +1.9 over MIXR; L3 PASS; V1/M5 FAIL, mix7 best
   80.3–80.7; V2 PASS; training gains shrink under voting). **m3-dpo-data** (D1/D2 FAIL: all-7473-q arms COLLAPSED to
   62% via verbosity, 35% cap hits, margins 13–15; D3 PASS SOUPS +1.5 over seed mean). Review: soup relabelled
   "≈ best seed, insurance" (paired tests in m3-dpo-data README).
2. **m3-dpo-reg queued on Modal (`run.py 255`, #52):** S (3000 q, lr 5e-5) vs M (7473 q, steps-matched) vs R (7473 q, all
   pairs, lr 2e-5), 2 seeds each + soups, greedy on full test with cap-hit counts. R1 mean(R)−mean(S) ≥+1 (pred +0.5);
   R2 M−S ≥+1 (pred +0.3); R3 no collapse in M/R (pred PASS); R4 S−BASE ≥+2; R5 soup ≥ best−0.5.
   **Back →** `python experiments/m3-dpo-reg/analyze.py`. R1 PASS → data scales with gentler lr; retry M6 (round 2,
   BASE reference, lr 2e-5) on Kaggle. R3 FAIL on R → length-normalised DPO. R1 FAIL & R3 PASS → one round saturates
   ~+3–4; M5 then needs teacher SFT at scale (T3D ≈ SFT on 3B text) — consider SFT-only arm vs T3D.
3. Kaggle idle (1180/1440 used on 11-29); queue the conditional follow-up once m3-dpo-reg is back.
   M5 honest status: best 1.5B mix7 80.7 vs 83.2 needed; trained arms tie under voting. Reassess M5 at the 12-27 check.
4. Done #47: m3-dpo-mech (gain = +136 fixed −85 broken/seed). Done #51: soup works, anchor doesn't.
5. **Done #49:** mix7-earlystop (analysis): lossless PAL-first stopping gives identical mix7 answers at 0.72× tokens
   (1113 → 804 tok/q on mixvote2; E1 FAIL 18.8% in list order, E2 PASS). Apply to m3-dpo-label arms if mix7 > 1377 tok/q.
   Thread 4: Modal approved #50 (one L4/job, ≤300 min, ~$28/mo ≈ +10–15% throughput; main value: no Kaggle quota wait).
   Quota helper: `python self/tools/gpu_quota.py` (#49: iter fits ~11-28 19:42, label ~11-29 03:45).
6. Roadmap check done early (#47, M5 formal on GSM8K: ≥83.2; M6 compounding added). Next check ~2026-12-27.
   Snell 2408.03314 / Wu 2408.00724 / ScPO 2411.04109 are cited in knowledge notes.

## Open questions
- Label source: at 0.93 precision, gold labels add nothing (m3-dpo-label L1). Open: why do gains saturate ~+3–5 greedy
  and shrink under voting? (over-optimisation → m3-dpo-reg)
- Can a small model write its own simulator if shown *how to transcribe a list* (no domain solver)? (low priority)
