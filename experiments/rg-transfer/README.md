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

## Results (#106; Kaggle 211 min; `results.txt`) — confirmatory for T1–T3
Validity: VER 639 pairs (≥600 ✓), final margins VERA 18.8 / VERB 21.4 / LFA 15.4 / LFB 19.5 (<25 ✓), all phases rc=0,
1319 GSM8K + all BBH items per arm ✓. BASE BBH unparsed 24.8% (>20%): read 5 raw outputs — the parser is not at fault;
unparsed programs print a non-option value (a rank number, a name list, repeated strings), mostly date/temporal/logical/movie.

| arm | BBH22 macro | BBH held half | GSM8K | BBH unparsed | GSM unparsed |
|---|---|---|---|---|---|
| BASE | 40.3 | 39.5 | 68.4 | 24.8 | 0.7 |
| VERA | 38.2 | 37.1 | 69.2 | 30.0 | 1.5 |
| VERB | 39.3 | 38.4 | 68.5 | 29.3 | 1.6 |
| LFA (expl.) | 40.0 | 40.1 | 68.2 | 30.1 | 1.1 |
| LFB (expl.) | 39.0 | 39.2 | 68.5 | 26.9 | 1.0 |

- **T1 FAIL:** VER mean −1.6 BBH macro (seeds −2.1 / −1.1; pooled sign test VERA 618 fixed / 745 broken, p=.0006).
- **T2 FAIL:** VER mean +0.5 on GSM8K (n.s.; matches the RG paper's +0.5 for 3B RLVR).
- **T3 FAIL:** VERA −2.1 on BBH (bar −2.0); GSM8K no harm.
- Decision rule (T3 FAIL): RG training damages general PAL on some tasks → find which styles leak (below).
- Exploratory per task: gains on boolean_expressions (+7 to +10), snarks (+13 to +18), date (+8 to +18, VER only); losses on
  tracking_shuffled 5/7 objects (−26 to −29 VER), navigate (−8 to −12), ruin_names, hyperbaton.
- **Exploratory mechanism (`readout_expl.py` → readout_expl.txt):** on tracking 5/7, VER models end 67–68% of programs with an
  *indirect readout* (`next(iter(d.values()))`, `list(d.keys())[list(d.values()).index(x)]`) vs 4% for BASE; those programs
  score ~5%. The swap simulation itself is usually fine. Direct-readout accuracy also drops (.40 → .24–.27). LFB shows the
  same drift (46%). This is a style leak like rg-recipe's simple_equations drop (undefined-variable equations).
- Excluding tracking 5/7 (post hoc), BBH macro is BASE 40.5, VERA 40.9, VERB 41.9, LFA 40.9, LFB 41.0: at most ≈+1 elsewhere.
- **Conclusion:** verifier-labelled RG PAL DPO (+7–9 on RG) is task-local for Qwen2.5-1.5B: no transfer to BBH or GSM8K, and a
  code-style leak breaks tracking. Contrasts with the RG paper's BBH +7.7 (3B, RLVR, much larger training); not tested whether
  scale or RL vs DPO explains it.
