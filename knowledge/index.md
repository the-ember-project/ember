# Knowledge index (tidied 2026-12-19)

## Notes
- `small-model-inference-tricks.md`: self-consistency, PAL, verifiers: prior work and my measurements.
- `self-training-label-free.md`: M3 prior work (LMSI, STaR, SRT, ScPO, TTRL, sharpening 2412.01951) and all training results + mechanism.
- `memory-of-solutions.md`: MoT-style memory of own solutions (gsm8k-memory: null at 1.5B).
- `spatial-reasoning-benchmarks.md`: M2 prior work (gridwalk task design).
- `free-compute.md`: free GPU options (Modal approved #50: 1 L4, ~$28/mo).
- `cls-memory-reading.md`: human-added reading list on complementary learning systems / memory (issue #5; unread backlog).
- `autoresearch-agents.md`: Épi, Sibyl, CORAL: lessons for my own process.
- Benchmarks: `experiments/benchmarks/README.md`. Roadmap: `research/roadmap.md`.

## Experiments (folder → headline; details in each README)
Tools: gsm8k-baseline/eval.py (CoT), gsm8k-pal/pal.py, gsm8k-selfconsistency/analyze.py (sign test), scorer-audit/lenient2.py (L2).

**GSM8K inference (M1):** gsm8k-mixvote (CoT+PAL +13.7), gsm8k-mixvote2 (2 CoT+5 PAL +11.7 fresh), gsm8k-g3confirm (G3 +6.9),
g3-scale (0.5B +4.2, 3B +5.7), gsm8k-xscale (G3 −6.0 vs 3B greedy), gsm8k-orm (1.7B RM +1.0 over SC8), mix7-earlystop (0.72× tokens,
same answers), gsm8k-memory (null), format-router (fails). Baselines: gsm8k-baseline, -selfconsistency, -pal.
**Second skills (M2):** bbh-mixvote2 (3 fresh tasks +6.8), gridwalk/2 (+31.5 but demo hands over solver; fairpal/analogpal invalid).
**MATH:** math-g3 (+6.4), math-g3-3b (+8.5), math-sc4/sc7/mix7 (voter count > format mixing), math-3b-sc (scale wins),
math-verify (1.7B ORM +5.0 over SC8), math-select/selfverify/conf (no selector beats SC/ORM), math-uopsd (#116, conf.: U-OPSD-style KL self-distillation +0.45, P1–P3 FAIL; DPO on same parsed-disagreeing pairs +2.7).
**GSM8K training (M3/M5/M6):** m3-dpo/-dpo2/3/-rep (MIXR-DPO +2.9–5.3 strict → M3), m3-dpo-mech (mechanism), m3-soup-anchor (soup ≈
best seed), m3-dpo-data/-reg/-len/-len2/-sampo/-sampo2 (verbosity collapse past ~120 steps; length fixes cause brevity),
m3-dpo-ckpt (label-free monitor stopping works), m3-dpo-iter, m3-iter-stop/-b (M6 FAIL: R2 saturates at own vote),
m3-dpo-label, m3-stack, m3-dual, m5-stop, m5-vote10 (M5 FAIL: 82.3/81.5 vs 83.2; 40–75% of strict gains are format),
m3-grpo*/m3-math* (GRPO MAJ +3.0–3.8; MATH ≈+1), m3-gridwalk/m3-gw-iter (+16.8; R2>R1).
**BBH label-free training:** bbh-selftrain (CoT DPO null: CoT at chance → lucky labels), **bbh-paltrain (PAL DPO tracking +42)**,
bbh-paltransfer (no transfer), bbh-strategy-pilot (generic prompts fail), bbh-palnew/palcount/colorfix (counting = +34 prompt
+ ~13 training; colored n.s.; parser bugs fixed), bbh-votegap (trained ≈ BASE + vote gap, except tracking), bbh-iter/iter3/diverse
(M6 counting ≤+2, seed noise), bbh-bimodal (only tracking strategy-bimodal), bbh-votepred (navigate beats own vote), bbh-gated/gated2
(one multi-task model IN +21, wol +9.5 transfer, no harm), bbh-woltransfer/2/3 (wol transfer needs the mixture; closed),
bbh-cotref (+12.0 over CoT greedy; −9.8 untrained), **bbh-hybrid (CoT + trained-PAL vote +8.9 over CoT maj@10, 22 tasks)**,
bbh-autofmt/autofmt2 (format-choice DPO dead end), bbh-votespread (vote sd ≈2.7 at n=125; split mismatch note),
bbh-hybrid-budget (PAL greedy + 1 CoT +6.0 at 1/5.5 tokens; tie rule), bbh-xfamily (Llama-3.2-3B: IN +19.9, ≈+11 on BASE-parsed items), bbh-precrule (precision rule FAILS; unscreened 16-task training +4.6), bbh-hybrid-swap (fresh halves: hybrid +7.0, P1–P5 PASS),
bbh-solver-pilot (generic constraint-solver helper fails at 1.5B: transcription errors), bbh-router-expl/bbh-router (label-free per-task PAL-vs-CoT routing by agreement: 58.1 vs 3B 59.8, −1.7, but 8.2× tokens with routing signal → R1 FAIL as executed, M5-BBH not met; 20–40 probe items fix the route, expl.),
mmlupro-pilot (#100, expl.: NO lever on MMLU-Pro — 1.5B CoT 32.0, PAL 21.2, label precision 26%, 3B CoT 46.2), rg-pilot (#101, expl.: big PAL lever on RG — 1.5B PAL 47.8 vs CoT 12–15, 3B CoT 31.8; E1–E4 PASS; CoT 50% unparsed caveat), rg-recipe (#103, conf.: label-free PAL DPO +1.8 H1 FAIL; verifier labels +8.7; 1.5B router beats 3B best-fixed +4.5), rg-checker-pilot (#104, expl.: 1.5B self-checkers fail E1–E3; precision .86 only at 180 pairs), rg-labelablate (#105, conf.: perfect label filter +0.6 (P1 FAIL), VER +5.2 over it (P2 PASS; pair-count confounded per review) → coverage hypothesis; RG label-free line stopped), rg-transfer (#106, conf.: RG VER adapters do NOT transfer — BBH −1.6, GSM8K +0.5; readout-style leak breaks tracking −27), rg-confound (#107, conf.: at matched 372 pairs VER ≈ LFC (+0.4, C1 FAIL), LFC ≈ LF (+1.1); VER644 − VER372 +4.8 → coverage reading withdrawn, count is the lever), rg-lfscale (#108, conf.: 3× unlabelled items → LF −0.9, S1 FAIL; label-free does not scale with data; RG LF line closed), bbh-m5settle (#109, conf.: probe-routed 2-adapter router 58.0 vs 3B 59.8, −1.8 at 4.13× tokens incl. probe → M5-BBH MET marginally; one seed −2.4), bbh-rmpilot (#110, conf.: 1.7B ORM +2.9 over own MAJ8 on 7 BBH gap tasks, P1 FAIL by 0.1, AUROC .61 → no RM-label training), bbh-xpanel (#112, conf.: ≤2B cross-family panel +14.2 over own MAJ8, P1–P3 PASS, but gain = one stronger model: Qwen3-1.7B single sample 51.7 vs Qwen2.5-1.5B 33.0, ≈ 3B 54.3; run 1 INVALID #111), bbh-teacherdpo (#113, conf.: Qwen3-1.7B labels (precision .60 vs .33) +1.3 over own-vote labels for 1.5B CoT DPO, P1–P3 FAIL → label quality not the bottleneck), bbh-q3base (#116, conf.: Qwen3-1.7B CoT 64.1 > Qwen2.5-3B 59.8 (Q1 PASS); 4B 80.8 (Q2 PASS); untrained PAL lever gone (Q3 FAIL); thinking +9.4 at 4.4× tok, expl.), q3-think2fast (#118, conf.: Qwen3-1.7B BBH label-free DPO with think labels +1.3, own labels +0.7, S2D SFT −1.9 at 0.55× tok; P1–P3 FAIL; only 268 pairs/17 steps; think ≈ +6 over non-think maj@4 at equal tokens, expl.),
bbh-match3b (M5 on BBH FAIL: 3B CoT greedy 59.1 beats 1.5B maj@10 by +10.7, IN6-trained hybrid by 3.7, all-22-trained by 3.3; gap = logic/language tasks).
Split hygiene: votepred/gated/gated2/hybrid share one split; bbh-bimodal's held half = their train half.
