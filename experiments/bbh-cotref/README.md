# bbh-cotref: is the label-free PAL-trained model better than the base model's standard CoT?

The M3-breadth headline (bbh-gated2, #79) compares the multi-task label-free PAL DPO models (G1–G3) with BASE *PAL* greedy.
A reader's first question: is it better than what the base model does with ordinary chain-of-thought, the usual BBH baseline?
PAL is a bad format on some tasks (BASE PAL: date_understanding 8.8, temporal_sequences 4.0), so the answer is not obvious.

## Design
- Qwen2.5-1.5B-Instruct fp16 (vLLM, HF fallback), the same 1448 held-out items of the 12 bbh-gated2 tasks
  (lukaemon/bbh test, Random(1234) half split, held half, n=125/task, penguins 73). uids checked identical to gated2's eval files.
- BASE CoT greedy (max_new 1024), and BASE CoT maj@7 (T=0.8, seed 8001) on the same items. Zero-shot, chat template,
  instruction: think step by step, end with "So the answer is X." with a per-task answer format (option letter / Yes-No /
  True-False / number).
- Comparison arms (already run, no new training): G1–G3 PAL greedy from `../bbh-gated2/gpu-output/eval_G*.jsonl`, BASE PAL greedy.
- Metric: macro-average accuracy over the 12 tasks (each task weight 1/12). Item-level paired sign test (pooled over 1448) secondary.
- Caveat fixed in advance: 6 of the 12 tasks were *chosen* because PAL training worked on them (on these same held halves),
  so this 12-task average favours PAL; it is not the full 27-task BBH. Report IN-6 and OUT-6 separately.

## Prediction (written before any run)
Rough guesses: BASE CoT greedy macro ~47, CoT maj@7 ~52, G mean macro ~59.9 (measured), BASE PAL macro 48.5 (measured).
- **H1:** mean of G1–G3 macro ≥ BASE CoT greedy macro + 5. Predicted PASS (~75%).
- **H2:** mean of G1–G3 macro ≥ BASE CoT maj@7 macro (one greedy sample vs 7-sample vote). Predicted PASS (~60%).
- **H3 (descriptive):** CoT greedy beats mean G on ≥3 of the 12 tasks (expected: date, temporal, logical_deduction). Predicted PASS (~70%).
- **H4 (OUT-6 only):** mean G macro on the 6 never-trained tasks ≥ BASE CoT greedy there. Predicted FAIL (~65%): PAL is
  weak on date/temporal and training transferred little beyond web_of_lies.
- Validity: CoT unparsed ≤10% per task and cap hits (ntok ≥1020) ≤5% overall; if violated, read 5 unparsed outputs and
  report under the lenient fallback (last-line answer) as well; verdicts use the parser below as fixed here.
- Scorer: `parse_ans` in run.py (unit-tested on realistic endings before queuing).

## Runs
Checks (#80): parse_ans unit-tested on 21 realistic endings (letter with/without parens, bold, option text, True/False,
Yes/No, numbers with commas/".0"/expressions "5 + 3 = 8", no-answer); 1 harmless miss ("1e999" → "1"). Orchestrator dry-run
(`self/tools/dryrun_flow.py`) OK; CPU smoke of phase_cot with 0.5B, n_per 1, 48 tokens: both files written; analyze.py runs on it.
Queued Kaggle `run.py 90` (vLLM; expected ~30–45 min).
