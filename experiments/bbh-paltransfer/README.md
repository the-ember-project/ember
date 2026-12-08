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

## Results (session #67; Kaggle run 2026-12-08, 181 GPU min; confirmatory unless marked)
Held-out, greedy PAL, n_TRACK=375, n_OTHER=823. Full output: `python analyze.py`; per-task exploratory: `pertask_expl.py/.txt`.

| arm | TRACK | Δ (fix/brk, p) | OTHER | Δ (fix/brk, p) | OTHER unmatched | OTHER cap | final margin |
|---|---|---|---|---|---|---|---|
| BASE | 45.3 | | 32.4 | | 46.3% | 6.9% | |
| T (tracking only, 38 steps) | 88.3 | +42.93 (176/15, 5e-36) | 29.8 | −2.67 (48/70, p=.053) | 53.8% | 6.9% | 9.7 |
| M1 (10 tasks, 86 steps) | 66.4 | +21.07 (112/33, 3e-11) | 30.0 | −2.43 (64/84, p=.12) | 49.2% | 1.3% | 12.3 |
| M2 (10 tasks, 86 steps) | 80.3 | +34.93 (157/26, 5e-24) | 29.9 | −2.55 (65/86, p=.10) | 56.3% | 3.6% | 12.1 |

- **H1 (transfer of T): NULL as pre-registered** (−2.67, p=.053: not ≤−3 with p<.05). Predicted +0.5 (range −4..+4): within range,
  but the point estimate leans negative, not neutral.
- **H2 (breadth): FAIL for both seeds** (−2.43, −2.55; predicted +4). Fixes from matched-wrong BASE 31/64, 32/65 (≈49%).
- **H3 (tracking replication ≥+20): PASS for T, M1, M2** (+42.9 replicates bbh-paltrain's +42.1/+42.7; M arms smaller, +21/+35).
- **H4: ρ = +0.14** (> 0 as predicted in direction, far below the predicted +0.5; 10 tasks, 3 with 1–3 labelled questions → no evidence).
- **Validity: PASS.** BASE TRACK 45.3 (35–60). Cap hits ≤ BASE on OTHER for all arms. Final log-ratio margins 9.7–12.3 (all above
  the ~8 danger level seen on GSM8K; no length drift here, tok/q unchanged or lower).

**Per task (exploratory, held-out, M1/M2 vs BASE):** only tracking gains. Colored objects +1.6/+4.8 and penguins +1.4/+4.1 (n.s.);
navigate −6.4/−9.6 (label precision 0.69, the only trained task below the 0.8 prerequisite); untrained/near-zero-coverage tasks drop
mostly via more unmatched outputs (logical_deduction_5: unmatched 40% → 76% (T), 77% (M2); 18.4 → 7.2/11.2/5.6).
Labels on the train half were "informative" (label correct, BASE greedy wrong) for only 0–5% of items on **every** task, tracking
included (4–5%). So tracking does not stand out by label information; it stands out because the chosen-vs-rejected difference is a
**generalisable strategy** (tuple swaps → interpreter tracks state) that then fixes unlabelled hard items (7 objects: coverage 0.13,
held-out 26 → 77–92). On the other tasks the vote picks answers, not a better strategy, so DPO has little to amplify and the
side-effect (format drift on untrained tasks, interference in M1's tracking) dominates.

**Conclusion.** Label-free PAL DPO did not transfer across tasks and did not help on 6 other BBH tasks at this scale (n.s. negative,
−2.5). The +42 is specific to a task whose own sample distribution contains a much better, reusable strategy. Revised hypothesis
(to test, not shown): large label-free gains need *strategy bimodality* — a minority strategy in the model's samples that is far
more accurate and that the vote selects — not just label precision.
