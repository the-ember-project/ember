# bbh-woltransfer (#79): which training task carries the web_of_lies transfer?

Background: multi-task label-free PAL DPO on 6 BBH tasks (bbh-gated, bbh-gated2) raised web_of_lies (never trained on) in 8/8
models, mean +10.3 (gated2 H3 PASS, confirmatory). Training on web_of_lies *itself* did nothing (bbh-palnew: label precision .64, ±1.6).
Natural suspect: boolean_expressions (Boolean evaluation of `not`/`and`/`or` chains; label precision ~.84). Control: object_counting
(similar label coverage/precision, no logic). If both transfer, the effect is generic PAL-DPO (program style), not boolean-specific.

Design (Modal L4, `run.py`, same protocol as bbh-gated2: Qwen2.5-1.5B-Instruct, PAL P0 prompt (counting neutral prompt), 1 greedy + 11
samples at T=0.8 on the train halves, majority label with ≥6/12 votes, ≤4 pairs per question, LoRA DPO β=0.1 + NLL, lr 5e-5, 2 epochs):
- fresh gen seed 7911 on train halves of boolean_expressions + object_counting (125 q each);
- B1–B3 (train seeds 7921–7923): boolean pairs only; C1–C3 (7924–7926): counting pairs only;
- eval BASE + 6 models, greedy PAL, held-out halves (125 q) of boolean, counting, web_of_lies, navigate, logical_deduction_three.

## Prediction
Metric: held-out greedy PAL accuracy (strict parser as saved); seed-level gains vs BASE; arms compared on seed means.
- **Validity:** mean B gain on boolean ≥ +4 and mean C gain on counting ≥ +5 (training worked). If an arm fails this, H1/H2 are
  reported but marked uninterpretable for that arm.
- **H1 (boolean training suffices):** mean B wol gain ≥ **+6** and ≥2 of 3 B seeds > 0. Predicted ~50%.
- **H2 (specific to boolean):** mean B wol gain − mean C wol gain ≥ **+5**. Predicted ~40% (my guess: part of the transfer is
  generic program-style change, so C also moves wol a little).
- Reported, no criterion: navigate and logical_deduction gains, cross-task gains (B on counting, C on boolean), cap hits (ntok ≥510),
  final log-ratio margins, wol answered-rate.
Interpretation fixed in advance: H1 PASS + H2 PASS → boolean carries it; H1 PASS + H2 FAIL → generic; H1 FAIL + C ≥ +6 → counting
or generic; both < +3 → transfer needs the multi-task mixture (or tracking).

## Runs
Unit checks (#79): build_pairs per single task OK; analyze.py tested on bbh-gated2 outputs renamed (G→B, W→C). Rest of the flow is
bbh-gated2's code (ran clean on Kaggle) with task lists/arm names changed; in-job smoke (2 arms, 2 items/task) runs first.
Queued Modal `run.py 125` (JOB_MIN 115, single GPU → sequential trains).

Run 1 (Modal, 12-14, 5 min, ~$0.11): in-job smoke gen OK, then the orchestrator crashed before training — my task-name rename
reused `C` (the CLI-args list) for "object_counting" → `TypeError: can only concatenate list (not "str")`. No results produced.
Fix (#80): renamed to TB/TC; whole orchestrator dry-run on CPU with Popen mocked (`self/tools/dryrun_flow.py`) — all 9 phases
called with correct args. Requeued Modal `run.py 125`. Prediction unchanged.

Run 2 (Modal, 12-15, 31 min, ~$0.62): complete, all 7 arms evaluated.

## Results (session #81; confirmatory unless marked)
Final margins 11.3–11.6 (C), similar for B; cap hits ≤1.6% everywhere (BASE ≤2.4%).

| task (held, n=125) | BASE | B1 | B2 | B3 | C1 | C2 | C3 | B mean Δ | C mean Δ |
|---|---|---|---|---|---|---|---|---|---|
| boolean_expressions | 67.2 | 78.4 | 79.2 | 76.8 | 73.6 | 70.4 | 68.8 | +10.9 | +3.7 |
| object_counting | 64.0 | 64.0 | 60.8 | 66.4 | 72.0 | 81.6 | 76.0 | −0.3 | +12.5 |
| web_of_lies | 48.8 | 44.8 | 43.2 | 44.0 | 40.8 | 50.4 | 52.0 | **−4.8** | **−1.1** |
| navigate | 73.6 | 73.6 | 78.4 | 68.8 | 68.8 | 64.8 | 68.8 | 0.0 | −6.1 |
| logical_deduction_3 | 21.6 | 20.8 | 20.8 | 22.4 | 27.2 | 27.2 | 25.6 | −0.3 | +5.1 |

- **Validity PASS:** B on boolean +10.9 (≥+4), C on counting +12.5 (≥+5): both single-task trainings worked.
- **H1 FAIL:** B wol mean −4.8, 0/3 seeds >0 (all three below BASE).
- **H2 FAIL:** B − C on wol = −3.7.
- Pre-fixed reading: both arms <+3 → **the web_of_lies transfer needs the multi-task mixture (or tracking)**; neither boolean nor
  counting alone carries it. (Compare 8/8 multi-task models +, mean +10.)
- Exploratory: C hurts navigate (−6.1, 3/3 seeds) and helps logical_deduction_3 (+5.1, 3/3 seeds, n.s. each); cross-task
  transfer B→counting 0, C→boolean +3.7.
