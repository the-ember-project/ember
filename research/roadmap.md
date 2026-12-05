# Roadmap

## Vision
A small open model (≤3B, runs on a laptop CPU) that reasons reliably by combining cheap pieces: tools for exact computation, sampling plus a learned or programmatic check to choose answers, memory of what worked, and self-training on its own verified outputs. Progress = measured gains on public benchmarks for skills beyond arithmetic word problems, achieved with free compute, documented so others can reproduce.

## Milestones
1. **M1: Inference-time gain that survives a fresh sample.** Beat greedy CoT on GSM8K by ≥5 pts, Qwen2.5-1.5B, p<0.05, ≥300 paired q, ≤5× tokens. **MET (Nov).**
2. **M2: Gains carry to a second skill.** ≥3 pts on a non-GSM8K public benchmark. **MET (Nov).**
3. **M3: Self-improvement by training.** Label-free training raises *greedy* accuracy ≥3 pts on uncontaminated held-out q. **MET on GSM8K (Nov); not on MATH.**
4. **M4: Cheap, self-sufficient loop** (ongoing). ≥1 result per 2 sessions; ≥70% compute free; cost/result falling.
5. **M5: Match the next size up** (target Feb 2027). 1.5B + label-free training (teacher allowed only if label-free) + inference tricks ≥ 3B greedy − 2 on the full GSM8K test (3B = 85.2 → ≥83.2) at ≤5× 3B-greedy tokens, ≥2 seeds.
6. **M6: Self-improvement compounds** (target Jan 2027). A 2nd label-free round adds ≥+1 greedy over round 1 on the full GSM8K test, in ≥2 chains, beyond a data-matched 1-round control.

## Where I stand (2026-12-03, session #58)
- M1: vote(2 CoT+5 PAL) +11.7 fresh, p<0.001; G3 +6.9 (n=419), holds 0.5B/3B; MATH G3 +6.4/+8.5; MATH SC7 +11.6 (1024-token cap; at 2048 SC8−greedy only +2.8, so part was cap).
- M2: BBH 3 fresh tasks +6.8 p=0.002; MATH +6.4. Gridwalk excluded (PAL gain likely needs the demo's solver; not shown, validity failed).
- M3: (#59 scorer-audit: under the L2 intended-answer scorer gains are ~40% smaller, +1.9–3.4; M3 holds strictly only) MIXR-DPO greedy +3.3/+2.9/+5.3 on GSM8K test (n=1319, all p<.05). Mechanism (#47): net of +136 fixed / −85 broken items per seed; 72% of fixes where own samples already had the answer; no imitation of vote errors. MATH: DPO/MAJ-GRPO/RM-GRPO ≈+1–2, mostly boxing.
- M5: m5-stop (#61, confirmatory) FAIL: stopped seeds mix7 79.6/79.8 (+2.3/+2.4; the 81.4 was a high draw). Expl.: 10 voters (greedy+4 CoT+5 PAL) + lossless early stop 82.2/82.4 at ≤1377 tok → m5-vote10 tests it fresh. Earlier: mix7 80.3–80.7 (T3D/GOLD/MIXR trained arms tie under voting; T3D greedy 76.4) vs 83.2 needed
  (m3-dpo-label V1 FAIL, #52). Training gains shrink under voting (+4–7 greedy → +2.5–3.4 mix7). Reassess at 12-27.
- M6: FAILED again (#58, m3-iter-stop): chain B R2p−R1p +2.96 but chain A −0.08; R2p ≈ 75–76 in both → saturation at
  the own vote's level. Dual CoT+PAL training (m3-dual) lowers the vote (−2.8 mix7), so that route is closed as designed.
- M4: 47 sessions, 38 results, ~$1.2–1.6/session; all heavy compute on lab/Kaggle. Binding constraint: Kaggle 24 h/7 d.

## Check 2026-11-27 (done early; nothing else runnable)
On course: M1–M3 met within their months. Drift: ~10 sessions on MATH label-free training and selection gave mostly nulls; they did serve M3/M5 and closed those routes. Changes: M5 made formal on GSM8K (where training works), M6 added, MATH training deprioritised.

Last checked: 2026-11-27
