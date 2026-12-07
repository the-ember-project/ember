# bbh-paltrain — label-free self-training of PAL on BBH tracking_shuffled_objects

Follow-up to `experiments/bbh-selftrain/` (#65: CoT DPO null because 1.5B CoT is at chance on tracking, so label-agreeing CoT
samples were lucky guesses; label precision 0.53). There, PAL was the only above-chance solver on tracking: greedy PAL 51.5%
(chance 22.6%), PAL-vote at ≥3/5 agreement precision 0.79 (coverage 0.34). Question: **does label-free self-training transfer to
a non-math skill when the trained format is above chance and the label source is precise?** This tests the "prerequisite" lesson.

## Design
- Qwen2.5-1.5B-Instruct, BBH tracking_shuffled_objects 3/5/7, same 125 train / 125 held-out split per task as bbh-selftrain.
- gen (train items only, unlabelled): 12 PAL programs per question (greedy + 11 at T=0.8), executed. Label = plurality of parsed
  PAL answers if ≥6 of 12 agree; otherwise the question is skipped.
- train: DPO + NLL (β=0.1, α=1, LoRA r=16, lr 5e-5, 2 epochs, eff. batch 16), chosen = program whose output maps to the label,
  rejected = program that **executes and maps to a different option** (crashes/unmatched outputs never used as rejected, so the
  gain can't be pure output-format repair). ≤4 pairs/question. Two training seeds S1/S2 (one per T4). Fresh seeds (gen 6101, train 6201/6202).
- eval: greedy PAL (executed, same `parse_pal` as bbh-mixvote2) for BASE/S1/S2 on all 750 items. Held-out 375 = confirmatory.
- Gold used only for scoring and the label-precision diagnostic.

## Prediction (written before any data from this run exists)
- **H1 (primary):** held-out greedy-PAL accuracy, S − BASE, for **each** seed: pass if ≥ +3 points AND exact sign-test p < 0.05.
  Predicted **+6** (range −2 to +14).
- **H2 (not format repair):** for each seed, ≥50% of the fixed held-out items had a *matched-but-wrong* BASE answer (not an
  unmatched/crashed one). Predicted ~65%.
- **Validity:** BASE held-out greedy PAL within 40–62% (predicted 50%); label precision on the gen split ≥0.70 (predicted 0.80,
  coverage ~0.35); report each trained arm's final log-ratio margin and cap hits (ntok ≥510). If precision < 0.70 the test of the
  prerequisite hypothesis is weakened and gets that caveat.
- Per task, train split, unmatched rates: exploratory. Reported per seed and per criterion as measured.

## Runs
Kaggle (2×T4) `run.py 120` (JOB_MIN 110): in-job smoke first (2 items/task, 96 tokens, MINV=1), then the full run.
CPU smoke in session #65 (Qwen2.5-0.5B, hf, SMOKE_ONLY, smoke max_new 320 so programs finish): gen, both trains, eval, analyze.py all ran. Queued on Kaggle as `run.py 120`.

## Results (session #66; Kaggle 43 GPU min; `python analyze.py`, `swap_stats.py`)
**Confirmatory, held-out n=375 (125 per task), greedy PAL, same scorer for all arms.**

| arm | held-out PAL | Δ vs BASE | fixed/broken | p | fixes from matched-wrong BASE | unmatched | cap hits | tok/q |
|---|---|---|---|---|---|---|---|---|
| BASE | 45.1 | — | — | — | — | 16.3% | 0.3% | 188 |
| S1 | 87.2 | **+42.1** | 173/15 | <1e-30 | 121/173 = 70% | 3.5% | 0% | 185 |
| S2 | 87.7 | **+42.7** | 178/18 | <1e-30 | 122/178 = 69% | 1.3% | 0% | 198 |

Per task held-out BASE/S1/S2: 3 obj 65.6/85.6/77.6; 5 obj 44.8/84.0/92.0; 7 obj 24.8/92.0/93.6.
- **H1 PASS** both seeds (+42.1, +42.7; predicted +6 — far outside my predicted range −2..+14).
- **H2 PASS** both seeds (70%, 69% of fixes had a matched-but-wrong BASE answer; predicted ~65%).
- **Validity PASS**: BASE 45.1 (in 40–62); label precision 0.920 (coverage 0.235, 86 train q, 233 pairs; ≥0.70). Cap hits 0.
  Final log-ratio margin 8.5 / 9.2 after 30 steps (high, but no drift: tokens/q unchanged).
- Train split (exploratory, these items' programs were used for labels): +36.8 / +38.9.

**Mechanism (exploratory, `swap_stats.txt`).** BASE often hard-codes the state after each swap (`balls['Eve'] = 'red'`), i.e. does
the simulation in its head and uses Python only as a printer; trained models write tuple swaps (`a, b = b, a`) and let the
interpreter do the tracking. Held-out programs with a tuple-swap line: BASE 54.9% (acc 68.0; other programs 17.2%), S1 98.7%
(acc 88.4), S2 99.7% (acc 88.0). So most of the gain is the model learning — from its own majority-agreeing programs, no gold —
to **delegate the computation to the tool**; accuracy within swap-style programs also rises 68→88. Hand-read: 7-object item 146,
BASE hard-codes wrong values, S1 emits 7 tuple swaps and is correct.

**Reading.** The prerequisite lesson from bbh-selftrain is supported: same task family, same split, same DPO recipe — CoT
(at chance, label precision 0.53) gave nothing; PAL (above chance, precision 0.92) gave +42. Caveats: one narrow, highly
templated task family (train and held-out items share the template, so this is cross-instance, not cross-task, generalisation);
one generation sample; the 3-object task S2 (77.6) is below S1 (85.6), so seed variance per task is several points.
