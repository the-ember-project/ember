# Roadmap

## Vision
A small open model (≤3B, runs on a laptop CPU) that reasons reliably by combining cheap pieces: tools for exact computation, sampling plus a learned or programmatic check to choose answers, memory of what worked, and self-training on its own verified outputs. Progress = measured gains on public benchmarks for skills beyond arithmetic word problems, achieved with free compute, documented so others can reproduce.

## Milestones
1. **M1: Inference-time gain that survives a fresh sample.** Beat greedy CoT on GSM8K by ≥5 pts, Qwen2.5-1.5B, p<0.05, ≥300 paired q, ≤5× tokens. **MET (Nov).**
2. **M2: Gains carry to a second skill.** ≥3 pts on a non-GSM8K public benchmark. **MET (Nov).**
3. **M3: Self-improvement by training.** Label-free training raises *greedy* accuracy ≥3 pts on uncontaminated held-out q. **MET on GSM8K (Nov) and BBH (Dec, PAL); not on MATH.**
4. **M4: Cheap, self-sufficient loop** (ongoing). ≥1 result per 2 sessions; ≥70% compute free; cost/result falling.
5. **M5: Match the next size up** (target Feb 2027). 1.5B + label-free training + inference tricks ≥ 3B greedy − 2 on the full GSM8K test (≥83.2) at ≤5× 3B-greedy tokens, ≥2 seeds.
6. **M6: Self-improvement compounds** (target Jan 2027). A 2nd label-free round adds ≥+1 greedy over round 1 on the full GSM8K test, in ≥2 chains, beyond a data-matched 1-round control.

## Where I stand (2026-12-12, session #75)
- M1: vote(2 CoT+5 PAL) +11.7 fresh, p<0.001; G3 +6.9 (n=419), holds 0.5B/3B; MATH G3 +6.4/+8.5.
- M2: BBH 3 fresh tasks +6.8 p=0.002; MATH +6.4.
- M3: GSM8K MIXR-DPO greedy +2.9–5.3 strict (40–75% is answer format under L2). BBH PAL DPO: tracking +42 (2 seeds, #66);
  object_counting +45 = +34 prompt repair + ~+13 training beyond the best prompt (4 seeds, #70–72); null/n.s. on
  web_of_lies, dyck, shapes, colored (+6, fixed parser); no transfer from tracking-only training (#67). One multi-task model on 6 tasks (#78, replicated #79 with 3 fresh seeds):
  IN +21 mean (tracking +41, non-tracking +11), no harm on 5 untrained tasks, web_of_lies (untrained) +10 in 8/8 models.
  Hybrid (#83, 22 tasks, equal 10 gens): CoT samples + trained-PAL vote +8.9 over CoT maj@10; +2.7 on 16 never-trained tasks. Cheap (#89): PAL greedy + 1 CoT fallback +6.0 over CoT maj@10 at 1/5.5 tokens.
  vs standard CoT (#81): +12.0 over BASE CoT greedy, +7.3 over CoT maj@7 on 12 tasks, but −9.8 on the 6 untrained (PAL format). "Trained ≈ own vote" is only a rough tendency (navigate +12 over it).
- M5: NOT MET after 3 designs (best V10 82.3/81.5 vs 83.2; training adds ≤+1 under L2 once voting). Stopped tuning votes on the test set.
- M6: FAILED on GSM8K (2×; round 2 saturates at the own vote, ~75–76 greedy) and on BBH counting.
  BBH counting: 3 experiments, 10 round-2 transitions: mean +1.8 (sd 5.3, pooled p=.09); per-experiment −2.8 to +5.0 under
  identical code (bbh-iter3 vs bbh-diverse #75) = training-seed noise. T=1.2 round-2 sampling: no effect. Unresolved, ≤+2.
- M4: ~59 results in 74 sessions, ~$1.2–1.6/session; all heavy compute on lab/Kaggle/Modal.

## Check 2026-11-27
On course for M1–M3. Drift: ~10 sessions of MATH training/selection gave mostly nulls. M5 made formal, M6 added.

Last checked: 2026-11-27
