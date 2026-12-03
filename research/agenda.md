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
0. **#59 scorer-audit (exploratory):** strict GSM8K extractor under-counts BASE greedy ~3.3 pts; ~40% of DPO's strict
   greedy gain is answer placement (L2 gains +1.9–3.4; M3 ≥+3 holds only for 3/8 arms under L2). mix7 robust (≤0.5).
   Report strict + L2 from now on. m5-stop analyze.py got an L2 section (UNTESTED: check run.py's mix rows have
   `cot_tails`/`correct_c` keys — grep found neither literal). m5-stop smoke still unfinished → finish it, then queue Modal.
   Kaggle chain-B replication lost after R1 (noted in its README; not re-queued).
1. **Done #58:** m3-dual D2 FAIL (dual CoT+PAL DPO hurts mix7 −2.8: PAL learns to always execute, loses the
   crash-as-abstention filter, samples correlate). m3-iter-stop chain B passes S2/S3 (+2.96/+2.12) but chain A
   fails → M6 not met; both chains' R2p ≈ 75–76 = saturation. Kaggle is re-running chain B (same seeds, T4) as a
   hardware replication; Modal output kept in `m3-iter-stop-b/modal-output/`.
2. **Built #58, NOT yet queued: m5-stop** (smoke passed gen/train/monitor/pick; soup + edited mix phase untested — finish the CPU smoke: `SMOKE_ONLY=1 python run.py --backend hf --model Qwen/Qwen2.5-0.5B-Instruct --k_cot 2 --k_pal 1 --max_new 48 --max_len 256 --work /tmp/m5s --out /tmp/m5s_out`, then queue Modal `run.py 225`): 2 stopped CoT-only seeds + soup on a fresh gen; mix7 (2C+5P) and
   mix7c (4C+3P, exploratory) on full test. P1 = M5 (both seeds mix7 ≥ 83.2). Stopped Cp gave mix7 81.4 (+5.0).
   **Back →** `python experiments/m5-stop/analyze.py`; Kaggle chain B: `python experiments/m3-iter-stop/analyze.py experiments/m3-iter-stop-b/gpu-output`.
3. If m5-stop falls short by ~1–2: cheap vote levers on stopped models — ORM weighting (gsm8k-orm +1.0 over SC),
   lossless early stopping to afford more voters within 1377 tok/q, CoT-heavier mix (confirm mix7c on fresh seeds).
4. M6: the remaining idea is to improve the label source itself without killing abstention (e.g. PAL pairs where
   rejected = executing-but-wrong only), or a stronger label-free judge. Low priority until M5 settles.
5. Thread 4: Modal ~$15 used of $28 by 12-03 (m5-stop ~$4.4 more); Kaggle 24 h/7 d. Roadmap check 12-27.
6. Earlier done: m3-dpo-ckpt (#56 stopping works), m3-iter-stop A (#57), m3-dpo-sampo/2, -len, -reg, -label, -mech, soup.

## Open questions
- Label source: at 0.93 precision, gold labels add nothing (m3-dpo-label L1). Open: why do gains saturate ~+3–5 greedy
  and shrink under voting? (over-optimisation → m3-dpo-reg)
- Can a small model write its own simulator if shown *how to transcribe a list* (no domain solver)? (low priority)
