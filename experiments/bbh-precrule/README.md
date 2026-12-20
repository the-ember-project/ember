# bbh-precrule: does own-vote label precision predict which tasks gain from label-free PAL self-training?

## Why
bbh-xfamily H3 (#91) found that tasks whose own-vote PAL labels have precision ≥.8 gained +30.7 and the two below gained −1.6,
but the review (2026-12-20) rightly called that weak: 4 vs 2 tasks, the "meets" group dominated by tracking, which was
already known to gain. This is a pre-registered test of the rule on **16 tasks never trained on before** (bbh-hybrid's OUT+NEW:
navigate, web_of_lies, logical_deduction 3/5/7, date, temporal, penguins, tracking_3, disambiguation, geometric_shapes,
hyperbaton, movie_recommendation, ruin_names, salient_translation, snarks). Practical stake: if the rule holds, ~20 labelled
items per task are enough to decide whether label-free self-training on that task is worth doing; H4 asks whether a fully
label-free statistic (vote agreement) can do the same. Prior work: CoVerRL 2603.17775's "consensus trap" and TTRL/ScPO
majority-vote rewards; sharpening (2412.01951) predicts gains only where the vote already beats greedy.

## Design
Same recipe as bbh-gated2 G / bbh-xfamily: Qwen2.5-1.5B-Instruct, PAL samples (greedy + 11 at T=0.8) on the train halves
(Random(1234) split, ≤125/half), label = own vote with ≥6/12 agreement, DPO+NLL LoRA r16, lr 5e-5, 2 epochs, 2 seeds (one per T4).
Change: with 16 tasks there are more pairs, so pairs are randomly capped at 960 (= ~120 steps, the budget used before; verbosity
collapse was seen past ~120 steps). Evaluation: PAL greedy on held halves of all 16 tasks, BASE vs G1 vs G2.
Fresh seeds: gen 9211, train 9221/9222. Group membership is computed in-job from gen-time stats on the *train* half:
`label_cov` (share of items with a label), `label_prec` (share of labels equal to gold; gold used only for this diagnostic),
`agree` (mean top-answer share of the 12 samples, label-free). Kaggle `run.py 190`. Analysis `analyze.py` (tested on synthetic data).

## Prediction (written 2026-12-20, #92, before any run)
Gain = held-out PAL greedy accuracy, G − BASE, mean of the 2 seeds, per task. Signal tasks = label_cov ≥ .10.
| | Criterion | Pass if | Predicted |
|---|---|---|---|
| H1 | mean gain of signal tasks with prec ≥ .8 − mean gain of signal tasks with prec < .8 (needs ≥2 tasks per group, else NOT TESTABLE) | ≥ +5 | PASS (~60%), guess +8 |
| H2 | Spearman(label_prec, gain) over signal tasks | ≥ +0.30 | PASS (~55%), guess +0.4 |
| H3 | macro gain over all 16 tasks (multi-task label-free training on *unscreened* tasks does no net harm) | ≥ 0 | PASS (~60%), guess +3 |
| H4 | Spearman(agree, gain) over all 16 tasks (label-free predictor) | ≥ +0.30 | ~45%, guess +0.25 |
Also reported, no threshold: H1b = H1 on items BASE parsed (parse vs reasoning, per review of xfamily); per-task unparsed rates;
pooled sign tests. Validity: if BASE unparsed > 45% overall, verdicts still reported but flagged as parse-dominated; train
pairs < 300 per arm → H1–H4 invalid (too little training).
Expected groups (guess): meet = tracking_3, logical_deduction_3, penguins, navigate; text tasks (hyperbaton, snarks,
disambiguation, movie, ruin_names, salient) low coverage or low precision.

## Results (Kaggle run 2026-12-20, 134 GPU min; analysed #93; **confirmatory** for H1–H4)
Validity: BASE unparsed 30.4% (<45, verdicts not flagged, but parse effects are large on some tasks — see H1b and per-task
table in results.txt); 960 pairs and 120 steps per arm; final margins 7.7/7.8 (no over-optimisation).

| | Measured | Threshold | Verdict |
|---|---|---|---|
| H1 | meet (penguins, tracking_3: +9.5) − fail (6 tasks: +8.1) = **+1.4**; H1b on BASE-parsed items +5.2 | ≥ +5 | **FAIL** |
| H2 | Spearman(prec, gain), 8 signal tasks = **+0.14** | ≥ +0.30 | **FAIL** |
| H3 | 16-task macro gain = **+4.6** (+4.1/+5.1); pooled sign p=4e-4 / 5e-6 | ≥ 0 | PASS |
| H4 | Spearman(agree, gain), 16 tasks = **+0.41** | ≥ +0.30 | PASS |

Per-task gains (mean of seeds): hyperbaton +24.0, movie +24.4 (+5.0 on BASE-parsed), tracking_3 +20.4, disambiguation +9.2,
navigate +6.8, ruin_names +5.6, snarks +3.9; losses ≤ −6.8 (salient), date −5.2, logical_deduction_3 −4.0.

**Conclusion:** the precision ≥.8 rule from xfamily H3 (4 vs 2 tasks) does **not** replicate: only 2 of 8 signal tasks meet
it and one (penguins, prec .95) gained nothing, while hyperbaton (prec .73) gained +24. Unscreened multi-task label-free
training is still net positive (+4.6 over 16 tasks, both seeds), with losses small (≤ −7).

### Exploratory (after seeing results)
- H4's agreement correlation is a "signal vs no-signal" split, not a within-task predictor: among the 8 signal tasks
  Spearman(agree, gain) = −0.40. Train-half PAL greedy accuracy predicts as well (ρ +0.45 on gain, +0.67 on BASE-parsed
  gain) as agreement (+0.40/+0.66) and coverage (+0.40/+0.62). Precision: −0.01/+0.09. Simplest reading: tasks the model
  can already partly do gain; precision of the labelled subset adds nothing.
- **Hyperbaton mechanism (new kind):** BASE writes vacuous checking code (`if "old-fashioned" in option_A ...`) that almost
  always prints (A) (114/125 A vs gold 63/62). Trained models write a 2-line program that hard-codes a direct judgement
  (`correct_option = "B"`; 94–99% of outputs), answering B 79–83 times and reaching ~80%. The gain is *abandoning a
  biased pseudo-program* for the model's own direct judgement — the opposite of tracking (delegating to the interpreter).
  So label-free PAL DPO selects whichever format the vote favours, tool-use or not.
- movie_recommendation and disambiguation gains are mostly parse fixes (unparsed 52→26%, 34→17–30%; +5.0/+1.8 on
  BASE-parsed items). disambiguation G2 shifted to answering (C) 66 times (gold mostly A/B) — format drift, not reasoning.
- Penguins (prec .95, cov .90) gained −1.4: train greedy .86 ≈ share of items with a correct label (.86), no gap to
  sharpen. But that gap does not predict across tasks (Spearman(cov×prec − greedy, gain) = −0.45): hyperbaton
  (.32 vs .51) gained +24, i.e. it went well *beyond* its labelled-correct share — the format change, not the labels, did it.
