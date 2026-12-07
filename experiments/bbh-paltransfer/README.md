# bbh-paltransfer — does label-free PAL self-training transfer across BBH tasks?

Follow-up to `experiments/bbh-paltrain/` (#66: label-free PAL DPO on tracking_shuffled_objects 3/5/7 gave **+42 held-out greedy
PAL** in both seeds, label precision 0.92; mechanism: the model learns to write tuple swaps and let the interpreter track state,
tuple-swap programs 55%→99%). That was one templated task family. Two open questions:
1. **Transfer:** does a model trained only on tracking get better (or worse) at PAL on *unseen* BBH tasks?
2. **Breadth:** does the same label-free recipe, run on the train halves of 10 BBH tasks at once, raise held-out accuracy on
   tasks other than tracking, where PAL fits less well (bbh-mixvote2: greedy PAL unmatched 72% on logical_deduction_5, 93% on date)?

## Design
- Qwen2.5-1.5B-Instruct. Tasks: TRACK = tracking_shuffled_objects 3/5/7; OTHER (7) = logical_deduction 3/5, date_understanding,
  temporal_sequences, reasoning_about_colored_objects, penguins_in_a_table (146 items → 73/73), navigate (Yes/No; PAL prints Yes/No).
  Each task split in half by Random(1234) shuffle (first 125 = train, unlabelled; rest = held-out), same rule as bbh-paltrain.
- gen (train halves, fresh seed 6301): 12 PAL programs per question (greedy + 11 at T=0.8), executed; label = plurality if ≥6 of 12
  parsed answers agree. Pairs: chosen = program mapping to the label, rejected = program that executes and maps to a different
  answer (never crashes/unmatched), ≤4 pairs/q. Same DPO+NLL recipe as bbh-paltrain (β 0.1, α 1, LoRA r16, lr 5e-5, 2 epochs).
- Arms: **T** = trained on TRACK train halves only (train seed 6401); **M1/M2** = trained on all 10 train halves (6402/6403).
- Eval: greedy PAL, all items, BASE/T/M1/M2. Held-out halves are confirmatory. Gold used only for scoring and diagnostics.

## Prediction (written before any data from this run exists)
Held-out, greedy PAL, same scorer (bbh-mixvote2 `parse_pal`) for every arm; exact two-sided sign test on paired items.
- **H1 (transfer, T arm, OTHER pooled, ~823 items):** report T − BASE. Positive transfer if ≥ +3 and p<.05; negative transfer
  if ≤ −3 and p<.05; otherwise null. **Predicted: null, +0.5** (range −4 to +4): the learned skill (tuple swaps) is task-specific.
- **H2 (breadth, M arms, OTHER pooled):** pass if M − BASE ≥ +3 and p<.05, for **each** of M1 and M2. **Predicted +4** (range −2 to +12),
  i.e. a weak pass; and ≥50% of OTHER fixes come from matched-but-wrong BASE answers (else the gain is labelled mainly
  output-format repair). Predicted ~45% (i.e. I expect much of the OTHER gain to be format; reported as measured).
- **H3 (replication, TRACK pooled, 375 items):** T, M1, M2 each ≥ +20 over BASE with p<.05. **Predicted +35** for T, +30 for M.
- **H4 (prerequisite across tasks, exploratory with a pre-stated direction):** across the 10 tasks, Spearman ρ between label
  precision on the train half and the mean M held-out gain is > 0. Predicted ρ ≈ +0.5 (10 tasks: weak evidence either way).
- **Validity:** BASE held-out TRACK within 35–60 (bbh-paltrain 45.1); per-task label precision/coverage reported; cap hits
  (ntok ≥510) per arm ≤ BASE+5 points; final log-ratio margin per arm reported.
- Per-task numbers, train-half numbers and anything else: exploratory.

## Runs
Kaggle (2×T4) `run.py 170` (JOB_MIN default 150): in-job smoke (2 items/task) then full run. GPU0 trains M1 while GPU1 trains T then M2.
CPU smoke (session #66; Qwen2.5-0.5B, hf, SMOKE_ONLY, TASKS_OVERRIDE=tracking_3,navigate): gen, train T (tracking pairs only)/M1/M2,
eval of 4 arms and analyze.py all ran (18 min). Unit checks: options regex widened to (A)–(R) (reasoning_about_colored_objects has
18 options), navigate Yes/No parse, task filter in build_pairs. Queued on Kaggle as `run.py 170`.
