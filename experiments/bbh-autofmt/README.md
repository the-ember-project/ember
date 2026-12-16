# bbh-autofmt — can a 1.5B model pick its own reasoning format?

The pilot (`pilot.py`, below) is exploratory: pilot / data preparation for a label-free "format-choice" self-training experiment. No hypothesis is tested here.

## Why
bbh-hybrid (#83) showed that at 10 generations, voting CoT samples together with a label-free PAL-trained model's answers beats
a pure CoT vote by +8.9 macro on 22 BBH tasks. The gain comes from **format routing by abstention**: PAL wins where state
tracking or counting matters, and it fails to parse where text reasoning is needed (date, temporal), so the CoT samples decide there.
That routing comes from a hand-built ensemble that costs 10 generations. The next question is whether one model, given one prompt that allows
either format, can learn label-free *when* to write a program. That would be a small step toward learned tool-use choice. Format-level
"strategy bimodality" (bbh-bimodal found program-level bimodality only on tracking) should be far more common: per task,
one format is often much more accurate than the other.

## What the pilot measures (all exploratory; analysis in `analyze_pilot.py`)
BASE Qwen2.5-1.5B-Instruct, all 250 items (train + held halves) of the 22 bbh-hybrid tasks.
- AUTO-A prompt (hinted: "if it needs exact counting, arithmetic or state tracking, write a program; otherwise think step by step"): greedy + 6 samples (T=0.8, 1024 tok).
- AUTO-B prompt (unhinted, "use whichever is more reliable"): greedy only.
- Per task: the share of outputs that are code, accuracy by format among the samples (format bimodality), greedy and 6-vote accuracy on the held half,
  compared with saved BASE CoT greedy / CV10 and BASE PAL greedy from bbh-hybrid (same held items), and label coverage/precision on the train half.
- What would make a training experiment worthwhile: both formats appear (code share 10–90%) on a good number of tasks, and on tasks where one format is
  more accurate, the AUTO-A vote picks that format more often than greedy does.

## Runs
Built #83. Dry run (NGPU=2) passes; CPU smoke of the phase with 0.5B on 2 tasks × 2 items wrote the shard (0.5B at 96 tokens: mechanics only). Format label "P" = output contains a closed code block; its answer is the program's if parseable, else the text's stated answer (mixed outputs, seen in smoke). Queued Kaggle `pilot.py 100` (JOB_MIN 95).

## Pilot results (exploratory, #84; `analyze_pilot.py`, Kaggle 57 min)
Validity: unparsed 1.3%, cap hits 0.4%. Macro on the 22 held halves: AUTO-A greedy **44.3**, AUTO-B greedy 44.4, AUTO-A vote6 47.3;
saved refs: CoT greedy 42.7, CoT maj@10 47.4, PAL greedy 39.6, per-task oracle of CoT/PAL greedy 48.7.
- The model writes code under AUTO-A mostly where it should: samples 32–49% code on counting, boolean, multistep, tracking7; ≤7% on most
  text tasks. Code samples are more accurate than text samples where computation matters (multistep 82 vs 39, penguins 65 vs 49,
  boolean 81 vs 69, counting 62 vs 51), equal elsewhere.
- But it rarely codes on colored_objects (1%) or tracking3 (4%) where BASE PAL greedy beats CoT greedy by 15–27, and its AUTO-mode
  tracking programs are weak (tracking5 code 25% vs PAL-prompt greedy 44%).
- The 6-sample AUTO vote picks code more often than greedy only on multistep (31→57%); on boolean/counting less often.
- Label quality (held halves, estimated from saved samples, /tmp script recorded in transcript #84): AUTO vote6 plurality ≥3: cov .71,
  macro prec .52; adding 4 CoT + 3 PAL samples and requiring ≥57% agreement: cov .45, prec .71. So the own-AUTO vote alone is a weak label source;
  the forced-format samples add information. Decision: build training with both label sources (below).

## Training experiment (`train.py`, Kaggle; confirmatory)
BASE Qwen2.5-1.5B-Instruct. Generation on the **train halves** of all 22 tasks (125 items each, the same Random(1234) halves as bbh-hybrid):
6 AUTO-A samples + 4 CoT-prompt samples + 4 PAL-prompt samples per item, T=0.8, 1024 tokens, fresh seeds 8401/8402.
- **D (hybrid distillation)**: label = plurality of all 14 answers, needs ≥8 votes and no tie; chosen = random sample agreeing with the
  label (any format), rejected = random sample disagreeing (including unparsed); 1 pair per item; trained under the AUTO-A prompt.
- **S (own-vote sharpening, control)**: the same from the 6 AUTO-A samples only (label needs ≥4 of 6).
- Both: random cap of 880 pairs, 2 epochs (~110 steps), DPO β 0.1 + NLL (α 1), lr 5e-5, LoRA r16 — the bbh-gated2/hybrid recipe (run.py phase_train).
  Seeds D1/D2 = 8411/8412, S1/S2 = 8421/8422. D uses 14 generations per training item, S uses 6 (D − S includes that compute difference).
- Eval: AUTO-A **greedy, one generation**, held halves of 22 tasks (125 each), arms BASE, D1, D2, S1, S2; scored by pilot.py `score`
  (program's printed answer if the output contains code, else the stated answer). Analysis: `analyze_train.py`.

## Prediction
Metric: macro accuracy over the 22 held halves of AUTO-A greedy; arm value = mean of its 2 seeds. References from saved runs on the same
held items: pilot AUTO-A greedy 44.3, CoT maj@10 (CV10) 47.4, HB (7 CoT + 3 base PAL, weighted) 52.3.
- **H1:** D − BASE ≥ +5.0 (BASE = this job's AUTO-A greedy). P ≈ 50%.
- **H2:** D − S ≥ +2.0. P ≈ 50%.
- **H3:** D ≥ CV10 (47.4): one generation matches a 10-sample CoT vote. P ≈ 55%.
- **H4 (format choice is learned):** on PAL-better tasks {tracking5, tracking3, multistep, colored} (BASE PAL greedy ≥ CoT greedy + 10 in
  bbh-hybrid), D's share of code outputs in held greedy rises ≥ +20 points over BASE (mean over the 4 tasks, mean of seeds); AND on CoT-better
  tasks {boolean, logical3, logical7, date, temporal, disambiguation, movie, snarks} it rises ≤ +5. Both parts must hold. P ≈ 45%.
- Also reported (not pass/fail): per-seed values, pooled fixed/broken + sign test per seed vs BASE, per-task table, pair label precision and
  chosen-code share, final log-ratio margins, D vs HB/HG.
- **Validity** (checked before reading H1–H4): this job's BASE macro within ±3 of 44.3; trained arms' unparsed ≤10% of held items and cap
  hits (ntok ≥1020) ≤5%. If a trained arm fails validity, its hypotheses are reported as not interpretable.
