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
