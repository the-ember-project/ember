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

## Results (session #81; Kaggle run 2026-12-15, 30 GPU min; confirmatory unless marked)
Validity OK: CoT greedy unparsed 0.3% (max per task 1.6%), cap hits 0.6%; CoT samples unparsed 0.7%; mean CoT greedy 182 tokens.

| macro | BASE PAL-G | BASE CoT-G | BASE CoT maj@7 | G1 | G2 | G3 | G mean |
|---|---|---|---|---|---|---|---|
| ALL-12 | 48.5 | 47.9 | 52.6 | 59.4 | 59.7 | 60.7 | **59.9** |
| IN-6 (trained, selected) | 58.3 | 45.5 | 51.3 | 80.9 | 77.1 | 80.0 | 79.3 |
| OUT-6 (never trained) | 38.7 | 50.3 | 53.9 | 37.8 | 42.3 | 41.4 | 40.5 |

- **H1 PASS:** G mean − CoT greedy = **+12.0** (≥+5). Each G seed vs CoT-G pooled items: fixed/broken 383/211, 396/223, 403/212 (p<1e-11). *(Review 2026-12-20: carried by IN-6, selected on these items; OUT-6 −9.8.)*
- **H2 PASS:** G mean − CoT maj@7 = **+7.3** (≥0), with 1/7 of the samples. Pooled 328/227, 336/234, 347/227 (p≤2e-5).
- **H3 PASS:** CoT greedy beats G mean on exactly 3 tasks — date (47.2 vs 9.3), logical_deduction_3 (54.4 vs 25.6), temporal (16.8 vs 1.9), as predicted.
- **H4 FAIL (as predicted):** OUT-6 G mean 40.5 vs CoT greedy 50.3 = **−9.8**. The deficit is the PAL *format* (BASE PAL is already
  −11.6 vs CoT there), not training harm (G ≈ BASE PAL +1.8 on OUT-6).
- Per-task table: `analysis.txt`. Largest PAL-model wins over CoT: tracking_5/7 (+57/+60), multistep (+38), colored (+22), counting (+23).

**Reading.** The 12-task average favours the PAL model by +12 over standard CoT greedy and +7 over a 7-sample CoT vote, but
this rests on the 6 tasks chosen because PAL training worked; on the 6 others the PAL format loses ~10 points to plain CoT.
The honest headline: label-free PAL self-training makes a 1.5B model much better than standard CoT *on tasks that suit
programs*, and a per-task format choice matters as much as training. Oracle per-task choice (G vs CoT-G) would be 65.7 macro (11 tasks).

**Exploratory, label-free router** (`router_expl.py` → `router_expl.txt`): route each task to PAL (G) or CoT by which BASE
format's samples agree more with their own plurality (PAL samples from bbh-bimodal, held half; 11 tasks, tracking_7 has no PAL
samples). Fails: routes tracking_5, colored, navigate, boolean, wol to CoT (BASE PAL agreement is low exactly where training
later helps). Macro over 11: route(G|CoT-G) 56.5 < G alone 58.3; route(G|CoT-V7) 59.8 vs CoT-V7 56.0; oracle 65.7.
BASE-sample agreement is not a usable format router here.
