# bbh-bimodal: is "strategy bimodality" visible in a model's own samples, before training? (session #75)

Exploratory: data run. BASE Qwen2.5-1.5B-Instruct PAL samples (greedy + 8 at T=0.8, seed 7501/7502) on all items of 12 BBH tasks,
saving the full program texts (earlier gen files kept answers only). Uses: (1) read unmatched outputs and fix parser gaps before any
training (playbook rule: unmatched >10% → read 5); (2) build a label-free strategy-bimodality detector and check it on the tasks
where training results already exist; (3) pick a task for a confirmatory training test, with the prediction written beforehand.

## Why
bbh-votegap (#72, expl.): label-free PAL DPO lands trained greedy near the model's own vote on 7 of 7 non-tracking rows, but tracking
gains +19 to +43 beyond it, because its samples split into two reusable strategies (tuple-swap DELEGATE 68% accurate vs MANUAL 17%)
and training switches to the better one. The M6 line (later rounds) is unresolved at ~0–2 points (bbh-diverse #75) and dominated by
seed noise, so the more promising question is *where* one round can beat the vote: tasks with a minority strategy much more accurate
than the rest. Prior work on label-free self-training (TTRL, EVOL-RL, ScPO) frames gains as sharpening; strategy-level selection is
the part I haven't seen measured.

## Design
Tasks (12): tracking_5 (positive control), object_counting (N prompt), colored_objects, logical_deduction 3/5, date_understanding,
temporal_sequences, penguins, navigate, web_of_lies, boolean_expressions (new; prints True/False), multistep_arithmetic_two (new;
number). P0 prompt elsewhere. Parser = bbh-diverse's plus Python True/False → yes/no options (#73 gap). vLLM on 2×T4 (6 tasks per GPU),
HF fallback. Outputs: `gpu-output/gen_<task>.jsonl.gz` (texts, parsed answers, output tails, token counts, split) and stats files.

## Runs
CPU smoke (#75; 0.5B, HF, 4 tasks × 2 items, k=2): see below. Queued on Kaggle as `run.py 75`.
CPU smoke result: gen phase ran rc=0 on boolean_expressions, multistep_arithmetic_two, penguins, date (0.5B, max_new 160, so most
programs truncated → noexec; expected). Parser unit checks: True→(A) yes option, "-42", "1e400"→None, "False", "7.0"→7.
Program stderr is not saved; the texts are, so failures can be re-executed on CPU later.

## Results (exploratory, #76; Kaggle 51 GPU min, all 12 tasks complete)
`detector_expl.py` → `detector_expl.txt` (per-task stats + feature splits), `python detector_expl.py strat` → `detector_strat_expl.txt`.

**Parser gaps: none left of consequence.** Read 5 non-empty unmatched outputs on every task with unmatched >10%. Almost all are
genuinely wrong or malformed answers: dates/times not among the options, Python lists of all objects, `None`, prose, free-text
names. A v2 parser (zero-padded dates, 24h times, last number vs numeric options, "X tells the truth", "label: value") moves
greedy by ≤0.4 and the vote by ≤0.8 on every task. Unmatched is mostly non-executing or wrong programs (noexec 8–47%).

BASE PAL (strict; greedy / vote of 8 / unmatched%): tracking_5 43.6/54.0/37; counting(N) 62.8/73.6/8; colored 60.0/72.8/17;
logic3 20.8/32.4/47; logic5 20.4/23.6/56; date 11.2/42.8/83; temporal 4.4/18.4/80; penguins 82.2/89.7/21; navigate 74.4/68.0/17;
wol 50.4/56.8/26; boolean 67.2/80.0/13; multistep 91.2/98.0/3. PAL is below chance on date, temporal, logic3; near chance on wol.

**Bimodality detector.** Binary program features (tuple swap, dict, list, loop, if, def, import, string-literal print, ≥3 prints).
Per feature side with share 10–90%: oracle sample accuracy, and two label-free signals, within-side same-item answer consistency
and agreement with the item's vote.
- tracking_5 (positive control): `swap` programs (45% of samples) have accuracy 47.2 vs 12.8, consistency 28.3 vs 8.8, vote
  agreement 48.3 vs 25.2. Their *own* vote scores 63.6 vs full vote 53.6 (+10), the others' vote 24.8.
- **No other task has a side whose own vote beats the full vote** (oracle). Closest: colored `list` 56.4 vs full 72.8, date
  `import` (datetime) 26.8 vs 43.6, navigate both sides ≈63–64 vs 68.
- Label-free flags: requiring consistency gap ≥15 AND vote-agreement gap ≥15 flags tracking `swap` (+19.5/+23.1) and date
  `import` (+17.3/+20.8). Date is a false positive by the oracle: datetime programs are 79% precise when they print an option, but
  only 31% do, so their own vote covers 85/250 items. Counting `list` has a consistency gap of +19 but negative vote agreement
  (list programs consistently wrong: they count every item), so consistency alone is fooled by systematic errors.
- Against known training outcomes (bbh-votegap): tracking (+19 to +43 beyond own vote) is the only flagged task with training
  data; counting/colored/wol (−2.8 to +7.6 beyond vote) are not flagged. One positive, so this is a description, not validation.

**Reading.** With crude generic features, strategy bimodality of tracking's kind is rare: 1 of 12 BBH tasks. If the rule
"trained ≈ own vote unless bimodal" holds, label-free PAL DPO on the other tasks can be predicted from untrained samples. That
is tested confirmatorily in `../bbh-votepred` on 3 untrained tasks (boolean, multistep, navigate; navigate's vote is *below* its
greedy, so the rule predicts no gain there).
