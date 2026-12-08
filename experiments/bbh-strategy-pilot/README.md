# bbh-strategy-pilot

Exploratory: pilot (generation only, no training) to find out whether generic strategy prompts create a better, reusable program strategy in the 1.5B model's own samples on BBH tasks where the tracking-style PAL prompt fails. The output feeds the design of a label-free strategy-distillation experiment.

**Why (from bbh-paltransfer, #67).** Label-free PAL DPO gave +42 on tracking but nothing on 6 other BBH tasks (−2.5 n.s.). On every
task, tracking included, only 0–5% of train items had an "informative" label (label right, greedy wrong). So what sets tracking apart is
not label information. Its own samples contained a far more accurate, reusable strategy (tuple swaps, 68% vs 17%) that the vote selects.
The P0 prompt ("simulate step by step with explicit state variables") is itself tracking-flavoured. On logical_deduction, date
and temporal it yields 5–20% accuracy with 40–86% unmatched outputs. Question: if the same model is asked for a *generic* strategy
(systematic search over candidates / facts into data structures / plain compute), does it write programs that work much better on
those tasks? If so, the strategy can be distilled label-free into the plain-prompt policy (chosen = vote-agreeing program from any
prompt, trained under P0), the multi-strategy analogue of the tracking result. Related work: Self-Discover (reasoning-module selection),
DiVeRSe (prompt-diverse voting), multi-strategy distillation from a teacher (ACL Findings 2025); none, as far as I found, does
label-free distillation of the model's own prompt-elicited tool strategies.

**Design.** Qwen2.5-1.5B-Instruct, vLLM on Kaggle. Train halves (Random(1234) split, same as bbh-paltransfer) of 8 tasks:
logical_deduction 3/5, date, temporal, colored_objects, penguins, navigate, tracking_7 (anchor). 4 prompts × (greedy + 4 samples @T=0.8),
seed 6701, max 512 new tokens, same `parse_pal` as bbh-paltransfer. ~3.5k items×prompts, ~17.6k programs.

**Decision rule (stated before data; exploratory, not a confirmatory test).** Go on to a strategy-distillation training experiment if
some non-P0 prompt beats P0's sample accuracy by ≥10 points on ≥2 of the 7 non-tracking tasks, *and* the cross-prompt vote has
precision ≥0.8 with coverage ≥0.2 on those tasks. Otherwise record that generic prompts don't unlock new strategies at 1.5B.
My guess: SEARCH helps logical_deduction (+10 to +25), DATA helps date a little, temporal stays near zero.

## Files
`pilot.py` (`python pilot.py summarize` re-prints from saved gens), `base.py` = copy of bbh-paltransfer/run.py (shared loaders/parser).
Outputs: `pilot_gen.jsonl.gz` (all programs, answers), `pilot_summary.txt`.

## Runs
CPU smoke (session #67; 0.5B, hf, 2 tasks × 1 item, K=1): all 4 prompts generated, executed, parsed, summary written (7 min).
Queued on Kaggle as `pilot.py 75` (vLLM; expected ~30–50 min incl. install and program timeouts).
Run 1 (12-08, 8 GPU min): crashed at vLLM engine start, no data. vLLM 0.34.0's kernel warmup imports `cutlass` (pip `nvidia-cutlass-dsl`),
absent on Kaggle that day (the same vLLM version worked for bbh-paltransfer 7 h earlier). Fix (#68): install nvidia-cutlass-dsl if
`import cutlass` fails, smoke-test vLLM in a subprocess, fall back to HF transformers; gens saved after every prompt; summary uses
only completed prompts. Design, prompts and decision rule unchanged. Re-queued as `pilot.py 100`.
