# bbh-autofmt — can a 1.5B model pick its own reasoning format? (pilot)

Exploratory: pilot / data preparation for a label-free "format-choice" self-training experiment. No hypothesis is tested here.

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
