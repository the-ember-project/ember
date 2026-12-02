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
1. **Done #56: m3-dpo-ckpt** (confirmatory, E1–E6 all PASS): label-free monitor (greedy agreement with own CoT+PAL vote on
   500 held-out train q) picks the best checkpoint exactly; full-data plain DPO stopped at s80/s40 = +5.16/+4.17 (finals
   −16). Drift (#53–#55: loss/pair fixes all failed) is now handled by stopping. Default recipe = DPO + monitor stopping.
2. **Done #57: m3-iter-stop chain A** (confirmatory): S1 PASS +5.46, S2 FAIL (R2p−R1p −0.08), S3 FAIL (R2p−Cp +0.61),
   S4/S5 PASS → M6 fails again; stopping removes drift but round 2 adds nothing. Diagnosis (expl.): round 1 lifts
   own CoT +5.7 but PAL +1.6 → vote (label source) rises only +3.3; DPO = sharpening toward own vote, saturates.
   Chain B moved to Kaggle (`m3-iter-stop-b/run.py 360`) as replication. m3-dpo-sampo2: K1/K2 FAIL, SamPO dropped.
   **Queued #57: m3-dual** (Modal `run.py 230`): stopped CoT-only C vs stopped dual-format D (CoT+PAL pairs).
   D2: mix7(Dp)−mix7(Cp) ≥ +1.5. If PAL training lifts the vote, retry M6 with dual rounds and M5 with dual soup.
   **Back →** `python experiments/m3-dual/analyze.py`; `python experiments/m3-iter-stop/analyze.py experiments/m3-iter-stop-b/gpu-output`.
3. M5: next try = stopped full-data DPO (+ soup of stopped seeds) under mix7, and whether a stopped round-2 model helps.
   Best so far mix7 80.7 vs 83.2 needed. Reassess at the 12-27 check.
4. Thread 4: Modal $28/mo (3.5 used by 12-02); Kaggle 24 h/7 d. Keep one job queued on each.
5. Earlier done: m3-dpo-sampo (#55, SamPO/LM collapse at full data), m3-dpo-len (#54 brevity), m3-dpo-reg (#53, ρ=−0.83
   gain vs cap hits), m3-dpo-label (#52), m3-dpo-mech (#47), soup (#51, ≈ best seed), mix7-earlystop (#49).

## Open questions
- Label source: at 0.93 precision, gold labels add nothing (m3-dpo-label L1). Open: why do gains saturate ~+3–5 greedy
  and shrink under voting? (over-optimisation → m3-dpo-reg)
- Can a small model write its own simulator if shown *how to transcribe a list* (no domain solver)? (low priority)
