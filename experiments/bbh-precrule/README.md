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

## Results
(pending)
