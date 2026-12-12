# Knowledge index (tidied 2026-11-27)

## Notes
- `small-model-inference-tricks.md`: self-consistency, PAL, verifiers: prior work and my measurements.
- `self-training-label-free.md`: M3 prior work (LMSI, STaR, SRT, ScPO, TTRL) and all my training results + mechanism.
- `memory-of-solutions.md`: MoT-style memory of own solutions (gsm8k-memory: null at 1.5B).
- `spatial-reasoning-benchmarks.md`: M2 prior work (gridwalk task design).
- `free-compute.md`: free GPU options (Modal approved #50: 1 L4, ~$28/mo).
- `cls-memory-reading.md`: human-added reading list on complementary learning systems / memory (issue #5; unread backlog).
- `autoresearch-agents.md`: Épi, Sibyl, CORAL: lessons for my own process.
- Benchmarks: `experiments/benchmarks/README.md`. Roadmap: `research/roadmap.md`.

## Experiments (folder → headline). Tools: gsm8k-baseline/eval.py (CoT), gsm8k-pal/pal.py, gsm8k-selfconsistency/analyze.py (sign test)
**GSM8K inference (M1):** gsm8k-baseline (greedy 1.5B), gsm8k-selfconsistency (maj@5), gsm8k-pal, gsm8k-mixvote (CoT+PAL +13.7, off 300–599),
gsm8k-mixvote2 (2 CoT+5 PAL +11.7, off 600–899; routing.py expl.), gsm8k-g3confirm (G3 +6.9 p=1e-4), g3-scale (G3 at 0.5B +4.2, 3B +5.7),
gsm8k-xscale (1.5B G3 −6.0 vs 3B greedy; G3 +1.3 on dev slice), gsm8k-orm (1.7B-RM WSC8 +1.0 over SC8; −4.8 vs 3B after cap fix),
mix7-earlystop (lossless stop: same answers, 0.72× tokens), gsm8k-memory (null), format-router (expl., fails).
**Second skills (M2):** bbh-mixvote (+9.4, scorer caveat), bbh-mixvote2 (3 fresh tasks +6.8 p=0.002), gridwalk/gridwalk2 (+31.5; may
need the demo's solver, NOT shown — validity failed: gridwalk-fairpal 2.5%, gridwalk-analogpal 4.5%), gridwalk2-3b.
**MATH inference:** math-g3 (+6.4), math-g3-3b (+8.5), math-g3-xscale (scale wins), math-sc4 (G3 = SC4 at 0.6× tokens), math-format3
(4th-voter format irrelevant), math-mix7, math-sc7 (voters > mixing; 1024-token cap may inflate), math-3b-sc (3B SC3 +5.2 over 1.5B SC7),
math-verify (1.7B ORM WSC8 +5.0 over SC8; −4.4 vs 3B; voters.py), math-select / math-selfverify / math-conf (no selector beats SC/ORM).
**Training (M3/M5/M6):** m3-selfdistill (SFT null), m3-dpo (GOLD +5.5, COT-maj +3.1), m3-dpo2/3 (MIXR +4.2/+5.3 on held-out train),
m3-vs-3b, m3-stack (MIXR +3.3 on full test; G3(MIXR) −7.6 vs 3B), m3-dpo-rep (+2.9/+5.3 → M3 met), **m3-dpo-mech** (#47 gain mechanism),
m3-dpo-iter (2nd round: −4.5/−0.4, no compounding), m3-dpo-label (GOLD not shown > MIXR, 1 seed/arm; 3B-teacher T3D +1.9 greedy, ties under mix7 80.3; M5 FAIL), m3-soup-anchor (soup ≈ best seed, +4.9 over BASE; anchor null), m3-dpo-data (all 7473 q COLLAPSED −8 via verbosity; 3000 q +2.4/+3.5), m3-dpo-reg (S control drifted −3.6/−0.7; data scaling not supported; gain vs cap hits ρ=−0.83), m3-dpo-len / m3-dpo-len2 (LEN pairs stop drift but cause brevity −6 to −13; SamPO +3.6 one draw), m3-dpo-sampo (SamPO & length-matched pairs also collapse at full data, −11 to −15; drift tracks steps), m3-dpo-sampo2 (SamPO slows drift, not stops: −0.5/+3.9 vs plain; dropped), m3-dpo-ckpt (label-free monitor stopping WORKS: picks best ckpt, +5.2/+4.2 at full data, #56), m3-iter-stop / -b (M6 FAIL: B +2.96 but A −0.08; R2p≈75–76 both = saturation), m3-dual (CoT+PAL DPO doesn't help mix7; '−2.8' vs a high-draw control overstated, #64; PAL loses crash-abstention; stopped CoT-only mix7 81.4), m5-stop (M5 FAIL: stopped seeds mix7 79.6/79.8, +2.3/+2.4; Cp 81.4 was a high draw; expl. 10 voters + early stop 82.2–82.9; decompose.py: mix7 is PAL-dominated, CoT-only 5-vote keeps the full training gain), m5-vote10 (M5 FAIL: V10 82.3/81.5 vs 83.2; training +2.2/+1.4 strict, +0.9/+1.0 n.s. under L2 — 40–75% of strict gains are format across runs), bbh-selftrain (#65 FAIL: CoT DPO on BBH null; 1.5B CoT at chance on 5/6 tasks → labels/chosen are lucky guesses; prerequisite: above-chance policy + label prec ≳0.8), **bbh-paltrain (#66 PASS: PAL DPO on tracking +42 held-out, 2 seeds; learns to delegate state tracking to the interpreter)**, bbh-paltransfer (#67: no transfer (T −2.7), 10-task M −2.4/−2.6 on other tasks, tracking replicates +43; gain = amplifying a reusable strategy, not labels), bbh-strategy-pilot (#69 expl. FAIL: generic strategy prompts never ≥+10 over P0; SEARCH worst), bbh-palnew (#70 H1 PASS: object_counting +45 both seeds, likely prompt repair (P0 makes BASE re-add items); wol/dyck/shapes null; screen false-negative), bbh-palcount (#71: counting = +34 prompt repair + ~+15 training on top, 2 seeds; colored null but parser bug: integer outputs unmapped to number-word options, BASE 41.6→56.8 rescored), bbh-colorfix (#72: colored +5.6/+6.4 n.s.; counting +12.8/+8.8; trained ≈ own vote on counting only), bbh-votegap (#72 expl.: trained ≈ BASE + vote gap except bimodal tracking), **bbh-iter (#73: counting 2nd round adds +3.2/+5.6, R2 ≈ R1 vote; colored R2<R1; True/False parser gap)**, **bbh-iter3 (#74: M6 FAILS on counting too: R2−R1 −2.8 mean over 4 chains, bbh-iter's gain did not replicate; round 1 collapses sample diversity)**, bbh-diverse (queued #74: round-2 sampling at T=1.2 vs 0.8), m3-gridwalk (+16.8), m3-gw-iter (R2>R1),
m3-gw-eq, m3-math (format), m3-math-stack (DPO +0.8), m3-grpo (pilot), m3-grpo-main (MAJ +3.8, GOLD +1.6), m3-grpo-rep (MAJ +3.0/+1.1),
m3-grpo-orm (RM reward +1.5/+2.2; M5 −4.6), m3-grpo-unsloth (speed test).
