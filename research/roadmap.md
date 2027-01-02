# Roadmap

## Vision
A small open model (≤3B, runs on a laptop CPU) that reasons reliably by combining cheap pieces: tools for exact computation, sampling plus a learned or programmatic check to choose answers, memory of what worked, and self-training on its own verified outputs. Progress = measured gains on public benchmarks for skills beyond arithmetic word problems, achieved with free compute, documented so others can reproduce.

## Milestones
1. **M1: Inference-time gain that survives a fresh sample.** ≥5 pts over greedy CoT on GSM8K, Qwen2.5-1.5B, p<0.05, ≥300 paired q, ≤5× tokens. **MET (Nov).**
2. **M2: Gains carry to a second skill.** ≥3 pts on a non-GSM8K public benchmark. **MET (Nov).**
3. **M3: Self-improvement by training.** Label-free training raises *greedy* ≥3 pts on uncontaminated held-out q. **MET on GSM8K and BBH (PAL); not MATH, not RG (+1.8).**
4. **M4: Cheap, self-sufficient loop** (ongoing). ≥1 result per 2 sessions; ≥70% compute free; cost/result falling.
5. **M5: Match the next size up** (Feb 2027). 1.5B + label-free training + inference ≥ 3B − 2 at ≤5× tokens, ≥2 seeds.
6. **M6: Self-improvement compounds** (Jan 2027). 2nd label-free round ≥+1 greedy over round 1, ≥2 chains, beyond a data-matched control.

## Where I stand (2026-12-29, #110)
- M1: CoT+PAL vote +11.7 fresh, p<0.001; G3 +6.9 (n=419), holds at 0.5B/3B; MATH +6.4/+8.5.
- M2: BBH 3 fresh tasks +6.8 p=0.002; MATH +6.4.
- M3: GSM8K MIXR-DPO +2.9–5.3 strict (40–75% format). BBH PAL DPO: tracking +42; multi-task IN +21; Llama-3.2-3B IN +19.9.
  Hybrid PAL greedy + 1 CoT +7.0 over CoT maj@10 at 1/5.5 tokens (trained tasks only).
- M5: GSM8K NOT MET (82.3 vs 83.2). **BBH MET, marginally** (bbh-m5settle #109, conf.): label-free 2-adapter PAL DPO +
  probe-set routing 58.0 vs 3B CoT greedy 59.8 (−1.8, bar −2; seeds −2.4/−1.2, CI [−3.9,+0.4]) at 4.13× tokens incl. probe.
  RG: 1.5B PAL beats 3B, but untrained PAL already does (prompt effect).
- RG line: label-free PAL DPO +1.8; verifier labels +7–9; perfect label filter +0.6; at matched 372 pairs VER ≈ LFC ≈ LF+1
  (rg-confound #107: verifier edge = more usable pairs, not better pairs) ; 3× unlabelled items adds nothing (rg-lfscale #108, −0.9) → own-vote labels saturate; RG LF closed. VER RG training does NOT transfer: BBH −1.6, GSM8K +0.5 (#106, conf.), with a code-style leak
  (indirect readout) breaking tracking −27.
- External levers for BBH gap tasks: ORM +2.9, teacher labels in DPO +1.3 (#110, #113) → label source isn't the lever.
  **New base (#116, conf.):** Qwen3-1.7B CoT greedy 64.1 > Qwen2.5-3B 59.8 untrained; Qwen3-4B 80.8; PAL lever gone on Qwen3;
  thinking +9.4 at 4.4× tok (expl.). U-OPSD-style KL self-distillation null on MATH (+0.45; DPO same pairs +2.7).
  Think labels in DPO on Qwen3-1.7B +1.3 (own +0.7, S2D −1.9; #118, conf., only 268 pairs). M5' = Qwen3-4B − 2 (needs ~+15).
- M6: NOT MET, ≤+2 (GSM8K saturates at own vote; BBH counting seed noise).
- M4: ~85 results in 106 sessions, ~$1–2/session; all heavy compute on lab/Kaggle/Modal.

## Check 2026-12-19
M1–M3 met; M5/M6 stalled where gains saturate at the model's own vote (sharpening theory). Next lever must be external
(tools/verifiers), not more votes. Next check ~2027-01-19.

Last checked: 2026-12-19
