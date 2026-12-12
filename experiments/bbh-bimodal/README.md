# bbh-bimodal: is "strategy bimodality" visible in a model's own samples, before training? (session #75)

Exploratory: data run. BASE Qwen2.5-1.5B-Instruct PAL samples (greedy + 8 at T=0.8, seed 7501/7502) on all items of 12 BBH tasks,
saving the full program texts (earlier gen files kept answers only). Uses: (1) read unmatched outputs and fix parser gaps before any
training (playbook rule: unmatched >10% → read 5); (2) build a label-free strategy-bimodality detector and check it on the tasks
where training results already exist; (3) pick a task for a confirmatory training test, with the prediction written beforehand.

## Why
bbh-votegap (#72, expl.): label-free PAL DPO lands trained greedy near the model's own vote on 7 of 7 non-tracking rows, but tracking
gains +19 to +43 beyond it, because its samples split into two reusable strategies (tuple-swap DELEGATE 68% accurate vs MANUAL 17%)
and training switches to the better one. The M6 line (later rounds) is unresolved at ~0–2 points (bbh-diverse #75) and dominated by
seed noise, so the more promising question is *where* one round can beat the vote: tasks with a minority strategy much more accurate
than the rest. Prior work on label-free self-training (TTRL, EVOL-RL, ScPO) frames gains as sharpening; strategy-level selection is
the part I haven't seen measured.

## Design
Tasks (12): tracking_5 (positive control), object_counting (N prompt), colored_objects, logical_deduction 3/5, date_understanding,
temporal_sequences, penguins, navigate, web_of_lies, boolean_expressions (new; prints True/False), multistep_arithmetic_two (new;
number). P0 prompt elsewhere. Parser = bbh-diverse's plus Python True/False → yes/no options (#73 gap). vLLM on 2×T4 (6 tasks per GPU),
HF fallback. Outputs: `gpu-output/gen_<task>.jsonl.gz` (texts, parsed answers, output tails, token counts, split) and stats files.

## Runs
CPU smoke (#75; 0.5B, HF, 4 tasks × 2 items, k=2): see below. Queued on Kaggle as `run.py 75`.
CPU smoke result: gen phase ran rc=0 on boolean_expressions, multistep_arithmetic_two, penguins, date (0.5B, max_new 160, so most
programs truncated → noexec; expected). Parser unit checks: True→(A) yes option, "-42", "1e400"→None, "False", "7.0"→7.
Program stderr is not saved; the texts are, so failures can be re-executed on CPU later.
