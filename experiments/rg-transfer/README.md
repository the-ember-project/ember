# rg-transfer (#105): does verifier-labelled PAL DPO on Reasoning Gym make Qwen2.5-1.5B better on BBH and GSM8K?

## Why
rg-recipe/rg-labelablate (conf.): on Reasoning Gym (RG, 24 procedurally generated tasks with free programmatic verifiers),
verifier-labelled PAL DPO (VER) gives +8.7/+6.6 on RG itself, label-free own-vote DPO only +1.8, and a perfect filter on
own-vote labels only +0.6 more (coverage of contested items is the lever, which needs a verifier). RG verifiers are free and
unlimited, so the useful question is whether such training buys anything *off* RG. Prior work: the Reasoning Gym paper
(2505.24760) reports Qwen2.5-3B RLVR on RG math tasks → BBH +7.7, MATH +9.7, GSM8K +0.5 (CoT, RL). SynLogic/Enigmata
show transfer at 7B–32B. Earlier I found single-task BBH PAL DPO doesn't transfer (bbh-paltransfer) but a multi-task mixture
does to one related task (gated2: web_of_lies +9.5). New here: 1.5B, PAL format, small DPO (~640 pairs), BBH all 22 tasks + GSM8K.

## Design
Kaggle 2×T4, one job (`run.py`, copy of rg-labelablate/run.py + phase `evalx`; BBH prompts/parser from bbh-router via
`bbhlib.py`). Same RG gen seed 10101 as rg-recipe → same training samples. Arms: BASE (no adapter); VERA, VERB = VER DPO
(train seeds 10511/10512, fresh); LFA, LFB = own-vote LF DPO (10513/10514, run only if time allows — lower priority).
Eval: PAL greedy on BBH 22 tasks (bbh-router task list, ALL items, ~5.2k; bbh-router PAL instructions + parse_pal) and the
full GSM8K test (1319, "prints only the final number"). Programs run REPL-style (all code blocks joined, trailing bare
expression printed) for every arm. These benchmarks were never used to select or train anything RG-side.

## Prediction
Metrics: BBH macro accuracy over 22 tasks (all items), GSM8K accuracy; PAL greedy; same runner/parser for all arms. `analyze.py` → results.txt.
- **T1 (BBH transfer):** mean(VERA, VERB) − BASE ≥ +2.0 macro, and each VER seed > BASE. Guess: +1 (P ≈ 0.35).
- **T2 (GSM8K transfer):** mean(VERA, VERB) − BASE ≥ +2.0. Guess: +0.5 (P ≈ 0.3); RG paper saw +0.5 on GSM8K.
- **T3 (no harm):** each VER seed ≥ BASE − 2.0 on both benchmarks. P ≈ 0.6 (risk: the undefined-variable equation style
  that hurt simple_equations in rg-recipe).
- Descriptive (not pass/fail): unparsed % per arm; share of each gain on items BASE parsed (parse fix vs reasoning);
  held-half BBH macro (comparable to bbh-router's 58.1 router / 59.8 3B setting); LF arms' changes (exploratory).
- Validity: VER ≥ 600 pairs, final margin < 25, all evalx phases rc=0, ≥1200 GSM8K and ≥5000 BBH items per arm. If BASE
  unparsed > 20% on a benchmark, read 5 raw outputs before interpreting.
- Decision: T1 PASS → free RG verifier training is a general booster for 1.5B: scale it (more RG items/tasks) and plug the
  adapter into the BBH router vs 3B. T1 & T2 FAIL with T3 PASS → gains are task-local; RG training is only worth it for RG-like
  tasks. T3 FAIL → RG training damages general PAL; find which tasks/styles leak.
Confirmatory for T1–T3.

## Tests (#105)
`FAKE=1 NGPU=2 python self/tools/dryrun_flow.py run.py --work /tmp/dry --out /tmp/dry_out` → smoke + main flow, 10 phases rc 0.
`FAKE=1 XN=2 python run.py --phase evalx` on real BBH/GSM8K data (92 items); parser unit checks (bare-expression GSM program →
18; f-string "The answer is 18.0" → 18; option text → (B)); analyze.py on the fake outputs.
