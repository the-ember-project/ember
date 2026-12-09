# bbh-palnew: does label-free PAL DPO work on fresh task families?

**Why.** bbh-paltrain (#66) gave +42 held-out greedy PAL on tracking_shuffled_objects with label-free PAL DPO (chosen = programs
agreeing with the model's own 12-sample PAL vote). bbh-paltransfer (#67) showed no transfer and no multi-task gain on 7 other
BBH tasks, and bbh-strategy-pilot (#68) showed generic strategy prompts don't produce better programs there. Working
hypothesis: the gain needs a task whose natural program is a simple state simulation that the model *sometimes* already writes
(strategy bimodality), plus the prerequisite (greedy above chance+10, label precision ≳0.8). Here I test the mechanism on 4
BBH families never used before, each trained separately, and test whether the pre-training screen predicts which gain.

Tasks (lukaemon/bbh, 250 items each, Random(1234) shuffle, first half train / second half held-out, 125 each):
- web_of_lies (Yes/No; natural program: a boolean chain `t = not t`) — closest analogue to tracking.
- dyck_languages (closing brackets; natural program: a stack).
- object_counting (integer; natural program: sum of counts).
- geometric_shapes (11-way MC from an SVG path; natural program: count distinct vertices) — likely a prerequisite fail.

Method = bbh-paltransfer/run.py unchanged except tasks, PAL answer instruction per task and parsers (dyck: bracket chars of the
last printed line, Python list reprs joined; counting: exactly one finite integer on the last line; web_of_lies: Yes/No/True/False;
shapes: existing MC parser). Gen: greedy + 11 samples at T=0.8 (seed 6501) on train halves; label = PAL answer with ≥6/12
votes; ≤4 pairs/q (chosen agrees, rejected = parsed, disagreeing); DPO+NLL LoRA r16, lr 5e-5, β 0.1, 2 epochs, 16 pairs/step.
Arms: per task 2 seeds (W1/W2, D1/D2, O1/O2, G1/G2; train seeds 6511–6518), each trained on its own task's train half only.
Eval: held-out greedy PAL, BASE vs arm on the same 125 items, same parser (`analyze.py`).

## Prediction
Metric: held-out greedy PAL accuracy (n=125 per task), arm − BASE, exact two-sided sign test on discordant pairs, per seed.
Screen (computed on the train half before training, from gen_stats.json): PASS if BASE greedy PAL ≥ chance+10 (chance: 50 for
web_of_lies, 1/11≈9 for shapes, 0 for dyck and counting), label precision ≥0.8, label coverage ≥0.2.

- **H1 (mechanism generalises):** at least 1 of the 4 tasks gains ≥+10 with p<.05 in *both* seeds.
  Predicted: PASS, on web_of_lies.
- **H2 (screen predicts gain):** every screen-PASS task has mean gain (2 seeds) ≥+5 and every screen-FAIL task has mean gain <+5.
  If all 4 tasks land on the same side of the screen, H2 is untestable (report as such). Predicted: PASS.
- **Validity (per arm):** cap hits (ntok ≥510) ≤ BASE + 5 points; unmatched% reported per arm; final log-ratio margin reported.
  An arm failing validity is reported but its gain is not counted as support.

Predicted numbers (BASE held-out / mean gain): web_of_lies 60 / +12 (range +3 to +30); dyck 15 / +5 (0 to +15);
object_counting 65 / +3 (−3 to +10); geometric_shapes 15 / 0 (−5 to +5). Screen predicted: web_of_lies PASS (if prec ≥0.8),
object_counting PASS, dyck FAIL (precision), shapes FAIL.
Caveats fixed in advance: one generation sample; 2 training seeds; n=125 per task can only detect gains of ~+8 or more.

## Runs
CPU smoke (#69; 0.5B, HF, 2 items/task, K=5): gen, per-task training filter (W1 trained on web_of_lies pairs only), eval of
own-task items per arm, and analyze.py all ran; parser unit-tested on dyck list reprs / numbers / Yes-No. Added the
nvidia-cutlass-dsl install before the vLLM smoke test (strategy-pilot run 1 crash). Queued on Kaggle as `run.py 150`
(expected ~100 min: gen ~20, 8 trainings in 2 lanes ~45, eval ~20, smoke ~15).

Run 1 (Kaggle 2026-12-09, 72 GPU min, vLLM): complete. `python analyze.py` → `analyze_out.txt`.

## Results (#70) — confirmatory
Held-out greedy PAL, n=125 per task, gain vs BASE (fixed/broken, sign-test p):

| task | screen (greedy / prec / cov) | BASE | seed 1 | seed 2 | pairs |
|---|---|---|---|---|---|
| web_of_lies | FAIL (.54 / .64 / .49) | 49.6 | +1.6 (26/24, p=.89) | −1.6 (22/24, p=.88) | 171 |
| dyck_languages | FAIL (.00 / – / .00) | 1.6 | +0.0 (no pairs, untrained) | +0.0 | 0 |
| object_counting | FAIL (.34 / **.76** / .57) | 29.6 | **+45.6** (62/5, p=1e-13) | **+44.8** (61/5, p=3e-13) | 251 |
| geometric_shapes | FAIL (.10 / .00 / .01) | 6.4 | +4.8 (12/6, p=.24) | +9.6 (18/6, p=.023) | 2 (2 steps) |

- **H1 PASS** (object_counting, both seeds ≥+10, p<.05) — but on the wrong task: I predicted web_of_lies (+12) and
  object_counting +3. Validity PASS for every arm (cap hits ≤ BASE+5; counting unmatched 5.6% → 0.8%).
- **H2 UNTESTABLE** as pre-registered: all 4 tasks failed the screen. Note counting failed only on label precision (0.76 < 0.8)
  and gained +45, so the screen as written has a false negative (exploratory).
- BASE was far outside my predicted ranges on 3 tasks (web_of_lies 50 vs 60, dyck 1.6 vs 15, counting 29.6 vs 65).

## Exploratory notes
- **Why counting gained (raw outputs read, 2 fixed items):** the tracking-style P0 prompt ("simulates the situation step by
  step with explicit variables for the state") makes BASE re-add each listed item (`drum = 1` … `drum += 1`) or AND booleans
  (`toaster and bed and ...` → prints True). Trained models write `total = a + b + ...`. So the gain is at least partly the model
  learning, label-free, to ignore a mismatched prompt — "prompt repair". Tested in bbh-palcount (neutral-prompt control).
- geometric_shapes trained on only 2 pairs (2 steps) yet moved +4.8/+9.6, mostly by fewer unmatched outputs (24% → 14%/8%);
  a 2-step LoRA shifting accuracy this much says n=125 single-seed gains of <10 should be read as noise/format.
- web_of_lies: train-half (the trained items) fell −10/−8 (n.s.) while held-out was flat; label precision 0.64 ≈ greedy on
  covered items 0.61, so labels carried no information.
- `predictors_expl.py` → `predictors_expl.txt`: label-using "expected gain" EG = cov × (prec − greedy acc on covered items) is
  15.2 for counting (gain +45), 1.6 web_of_lies (0), 0 dyck/shapes, but only 2.4–4.0 for tracking (gain +42) and −6.4 for
  navigate (fell in multi-task). Label information alone does not explain tracking; it fits counting.
