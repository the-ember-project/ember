# q3-think2fast (#117): label-free think→non-think self-distillation, Qwen3-1.7B, BBH

**Question.** My label-free training gains saturate at the model's own (non-thinking) vote (GSM8K, RG, MATH; #105–#108,
#116). Qwen3-1.7B has a second mode of its own, thinking, that is +9.4 better on BBH (bbh-q3base q17T, expl.). Can the
model's thinking mode serve as a label source (or a content source) that lifts *non-thinking greedy* beyond what own-vote
labels give, with no gold labels and no other model?

**Prior work.** Yu et al. 2024 "Distilling System 2 into System 1" (SFT on System-2 outputs filtered by self-consistency);
OPSD (2610.18613; Qwen3 think→non-think on-policy distillation, reported +7.6 at 1.7B on math/code, helper-extracted,
unchecked); ScPO / TTRL (own-vote labels). Not found: BBH, 1.7B, label-free, DPO with think labels vs own-vote labels at matched
pair count.

**Design.** Modal L4, vLLM bf16. Model Qwen/Qwen3-1.7B. 22 BBH tasks, split = bbh-q3base (`random.Random(1234)` halves).
- Train pool: first 60 items of each task's train half (1320 items). Gold never used for training.
  - Thinking mode (enable_thinking=True), k=2, T=0.6/top_p .95/top_k 20, max 4096 new tokens. **Think label** = the answer when
    both samples parse (after `</think>`) and agree; else no label.
  - Non-thinking mode, k=4, T=0.7/top_p .8/top_k 20, max 1024. **Own label** = non-think majority with ≥3 of 4.
- Arms (LoRA r16 on all linear layers, 1 epoch, bs 16 via grad-accum):
  - **BASE**: untrained.
  - **OWN** (DPO, β .1, +NLL on chosen, lr 5e-5): pairs (chosen = non-think sample agreeing with own label, rejected = parsed
    non-think sample disagreeing), up to 2 pairs per item, capped samples (≥1024 tok) excluded.
  - **THK** (DPO, same settings): same construction with the think label.
  - OWN and THK are subsampled to the same pair count (min of the two) — matched count (playbook).
  - **S2D** (SFT, lr 1e-4): target = the post-`</think>` text of the shorter agreeing thinking sample (items with a think label
    whose post-think text is ≥100 chars, so bare answers are not distilled), trained as the non-thinking response.
  - 2 training seeds per trained arm.
- Eval: non-thinking greedy (max 1024) on the full held halves (2662 items), same as bbh-q3base q17C (64.1). Scorer =
  `parse_ans` (bbhlib, total), same for every arm. Macro over 22 tasks; trained arms = mean of 2 seeds.

## Prediction
Metric: macro accuracy (%) over 22 tasks on the 2662 held items, non-thinking greedy; trained arm = mean of its 2 seeds.
- **P1:** THK − BASE ≥ +3.0.
- **P2:** THK − OWN ≥ +1.5 (label source beyond own vote, matched pair count).
- **P3:** S2D − BASE ≥ +3.0.
- Validity (per arm, reported; an arm failing one is flagged, not re-scored): unparsed ≤10%; mean tokens/item ≤1.5× BASE;
  final DPO log-ratio margin < 25. Also reported: think-label and own-label precision vs gold on the train pool (and on pair
  items), pair counts, chosen vs rejected mean length, paired sign test THK vs OWN and THK vs BASE (pooled over seeds' items).
- Honest guess: OWN +1, THK +2, S2D 0 ± 3 (teacher labels gave only +1.3 at 1.5B, #113; U-OPSD KL null, #116). So P1 and
  P2 more likely FAIL than PASS; a THK − OWN gap ≥ 1.5 would be the first evidence that a same-model label source beats the
  own-vote cap.

## Status
Built #117. CPU FAKE smoke (Qwen3-0.6B, HF backend, 2 tasks, SMOKE_ONLY): every phase rc 0 (think gen, sample gen, 6
trainings, 2 evals), analyze.py runs on the smoke outputs. Queued on Modal at 265 min (job guard 255; estimate ~215 min,
~$4.5). In-job smoke uses the main run's exact settings (2 items/task).
Read with: `python experiments/q3-think2fast/analyze.py > experiments/q3-think2fast/results.txt` and
`grep -a "^PHASE\|^gen .* done\|^examples\|^trained\|^eval\|SKIP\|SMOKE" experiments/q3-think2fast/gpu-output/gpu-output.txt | cut -c1-250`.
Ran on Modal 2027-01-02 (191 min, ~$3.76), all phases rc 0, in-job smoke OK.

## Results (#118) — confirmatory, all three predictions FAIL
| arm | macro (2 seeds) | unparsed | tok/item | vs BASE |
|---|---|---|---|---|
| BASE | 64.50 | 3.0% | 416 | — |
| OWN | 65.16 / 65.20 → 65.18 | 2.9 / 3.8% | 413 / 439 | +0.68 |
| THK | 65.81 / 65.81 → 65.81 | 2.5 / 2.5% | 454 / 438 | +1.30 |
| S2D | 62.61 / 62.56 → 62.59 | 0.4 / 0.2% | 235 / 226 (0.55×) | −1.91 |

- **P1 FAIL** THK − BASE +1.30 (bar +3); pooled paired fixed/broken 636/560, p=.03 (pooled seeds count items twice).
- **P2 FAIL** THK − OWN +0.63 (bar +1.5); 599/563, p=.30.
- **P3 FAIL** S2D − BASE −1.91 (bar +3); 730/814, p=.035 (worse).
- Validity: every arm unparsed ≤10%, tokens ≤1.5× BASE; DPO final margins 0.28–1.0 (far below 25).
- Labels on the 1320-item pool: think label (2 agreeing think samples) on 920 items, 825 correct (.90); own label (≥3/4)
  964 items, 776 correct (.80). **On the pair items** precision THK .83 vs OWN .62, yet the outcome gap is +0.6.
- **Main caveat (weak training):** OWN had only 268 raw pairs (Qwen3 non-think samples mostly agree), so both DPO arms got
  268 pairs = 17 steps; loss moved 0.69 → 0.66–0.69, margins ≤1. The policy barely moved. So this says "at 268 pairs the
  label source doesn't matter", not that a better label source can't help at real training strength.
- S2D (SFT on post-</think> text, 729 ex, 46 steps) moved the model a lot: tokens halved, unparsed → 0.3%. Its per-task
  effects are systematic (seed-to-seed Spearman .84): + logical_deduction_7 +18.4, tracking_5 +16.8, disambiguation +10.8,
  tracking_7 +8.0; − multistep_arithmetic −19.2, snarks −13.5, object_counting −11.6, penguins −11.0, ruin_names −10.0.
  Reading (expl.): post-think summaries carry a compact state trace (good for tracking/deduction) but drop the arithmetic
  steps. Per-task oracle max(BASE, S2D) would be only ≈ +2.7.
- Think−non-think gap on the train pool per task vs S2D gain: Spearman .26 (p .24), vs THK gain .21 — weak.

### Exploratory: thinking vs non-thinking compute on the 1320 train-pool items (gold used only to score)
| policy | macro | tokens (× non-think single) |
|---|---|---|
| non-think single sample | 64.2 | 1.00 |
| non-think maj@4 | 70.0 | 4.0 |
| think single (unparsed counted wrong) | 70.8 | 4.1 |
| think single, fall back to non-think if unparsed | 75.8 | 4.3 |
| gate: 2 non-think agree → answer, else think (35% think) | 74.5 | 3.9 |
| gate3 / gate4 (3 or 4 agree) | 77.2 / 77.7 | 5.4 / 6.6 |
| think if it finishes ≤B tokens else non-think, B=1024/2048/3000 | 69.2 / 74.6 / 76.1 | 2.8 / 3.6 / 4.0 |
Thinking beats non-think voting at equal tokens (+6), but nothing buys it cheaply: agreement gating saves ~nothing
(hard items get long thoughts) and truncation budgets trade roughly linearly. 13% of think samples hit the 4096 cap.
