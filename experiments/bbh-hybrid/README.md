# bbh-hybrid: CoT samples + label-free PAL-trained model, one mixed vote, 22 BBH tasks

## Why
bbh-cotref (#81) showed the multi-task label-free PAL model (gated2 recipe) beats BASE CoT by +12 macro on 12 tasks, but only
on the 6 tasks chosen because PAL training worked; on the other 6 the PAL *format* loses ~10 to CoT. Exploratory, from saved
outputs (`../bbh-cotref/mixvote_expl.py`): a plurality vote over 7 BASE CoT samples + the 3 G models' PAL greedy answers (each
PAL answer weight 2) gave **70.9 macro vs CoT maj@7 52.6 and G alone 59.9**. Mechanism: PAL abstains (crash/unparsed 85–90%)
on date/temporal, so the vote falls back to CoT there, and PAL dominates where it is strong (tracking, multistep, counting).
That analysis was post hoc (weight chosen after looking, 3 different models, w ∈ {1,2,3}). This job tests it properly:
one trained model per seed (greedy + 2 samples), compute-matched CoT baseline, and 10 more BBH tasks never used before.
This is the GSM8K M1 recipe (CoT+PAL mixed vote) combined with M3 (label-free PAL training), on a public benchmark.

## Design
- Qwen2.5-1.5B-Instruct fp16, vLLM (HF fallback). Kaggle 2×T4.
- Tasks: IN-6 (trained: tracking_5/7, object_counting, colored_objects, boolean, multistep), OUT-6 (navigate, web_of_lies,
  logical_deduction_3, date, temporal, penguins), NEW-10 (never used in any experiment's training or selection: tracking_3,
  logical_deduction_5/7, disambiguation_qa, geometric_shapes, hyperbaton, movie_recommendation, ruin_names,
  salient_translation_error_detection, snarks — all multiple-choice). Held-out halves (Random(1234) split, ≤125 per task).
  Note tracking_3 is a near-relative of the trained tracking_5/7.
- Training: gated2 recipe unchanged (fresh gen seed 8111 on the IN train halves, 12 PAL samples, plurality ≥6 labels,
  DPO+NLL LoRA), two models G1/G2 (train seeds 8121/8122).
- Eval: BASE CoT greedy + 10 samples T=0.8 (max 1024 tokens, cotref prompt/parser, seed 8112); PAL greedy + 2 samples T=0.8
  (max 512) for BASE, G1, G2.
- Arms (no gold used anywhere except scoring):
  - **CV10** = BASE CoT maj@10. **CV7** = maj of the first 7 CoT samples.
  - **HG_s** = plurality over 7 CoT samples (weight 1 each) + G_s's 3 PAL answers (weight 2 each); unparsed answers abstain;
    ties go to the answer seen first (CoT samples first, as in mixvote_expl.py). 10 generations, same as CV10.
  - **HB** = the same with BASE PAL's 3 answers (mixing without training).
- Metric: macro accuracy (each task weight 1) over ALL-22, and over subsets. HG = mean of HG_1, HG_2.

## Prediction (written before any run)
- **H1 (headline):** HG − CV10 ≥ **+5** macro on ALL-22. Predicted PASS (~80%), point guess +9.
- **H2 (training adds beyond mixing):** HG − HB ≥ **+3** macro on ALL-22. Predicted PASS (~55%), guess +3.5 (gain sits on IN-6).
- **H3 (no harm on fresh tasks):** on NEW-10, HG_s ≥ CV10 − 1 for **both** seeds. Predicted PASS (~65%); risk: PAL parses a
  wrong option text consistently and outvotes split CoT.
- **H4 (never-trained, unselected):** on OUT-6 + NEW-10 (16 tasks), HG ≥ CV10 + 2. Predicted ~50%.
- Validity: CoT unparsed ≤10% per task (else read 5 unparsed and report) and CoT cap hits ≤5%; G training worked
  (IN-6 PAL greedy mean G − BASE ≥ +10). PAL unparsed rate per task reported (abstention is the routing mechanism).
- Reported without criterion: per-task table, CV7, CoT greedy, PAL greedy arms, pooled item sign tests, mean tokens per arm.

## Runs
Built #81 from bbh-gated2/run.py (gen/train unchanged) + bbh-cotref's CoT phase/parser; eval now samples greedy + 2 PAL.
Dry run (`NGPU=2 self/tools/dryrun_flow.py`) passes both 1- and 2-GPU flows. CPU smoke (0.5B, n_per 1, 22 tasks) of the changed cot/eval
phases wrote both files and analyze.py ran end-to-end on them. Item check: NEW-10 has 1214 held items (snarks 89), all with
parseable options; 1 ruin_names item's gold is not among its options (BBH quirk, same for every arm). Queued Kaggle `run.py 185` (JOB_MIN 170). Analysis: `analyze.py` (written before results).

Run 1 (Kaggle, 139 min) completed all phases (`vote done 2765s`) but **eval_COTV.jsonl (~7 MB) did not come back** (file too large
for the return path; all other files did). G1/G2/BASE PAL evals, COTG, gen stats and train logs are kept in `run1-output/`.
Run 2 (#82): `cotv.py` regenerates only the CoT maj@10 samples (same prompts, seed 8112, T=0.8, 1024 tokens), sharded over the
2 T4s, written gzipped with 120-char tails. Prediction unchanged. analyze.py reads the shards from gpu-output/ and everything else
from run1-output/. Dry run + CPU smoke of the vote_only phase (0.5B) + analyze.py on the smoke shard all pass. Queued Kaggle `cotv.py 70`.

## Results (run 2 + run1-output, #83) — confirmatory
Validity: CoT greedy cap 0.7%, sample cap 0.1%, max CoT unparsed 4.0% greedy (geometric_shapes) / 2.5% samples → OK.
G training: IN-6 PAL greedy gain G1 +18.7, G2 +8.8 → mean +13.8 ≥ +10 (passes as worded, on the mean; **G2 alone is below +10**,
a weaker seed). Full table: `analysis.txt`.

| macro | COT_G | CV7 | CV10 | HB | HG1 | HG2 | HG mean |
|---|---|---|---|---|---|---|---|
| ALL-22 | 42.7 | 46.1 | 47.4 | 52.3 | 57.4 | 55.2 | 56.3 |
| IN-6 | 46.0 | 49.6 | 51.3 | 64.9 | 79.1 | 74.5 | 76.8 |
| OUT-6 | 49.8 | 53.2 | 54.3 | 56.0 | 56.4 | 55.9 | 56.2 |
| NEW-10 | 36.4 | 39.8 | 40.9 | 42.6 | 44.9 | 43.2 | 44.1 |
| OUT+NEW-16 | 41.4 | 44.8 | 45.9 | 47.6 | 49.2 | 48.0 | 48.6 |

- **H1 PASS:** HG − CV10 = **+8.9** on ALL-22 (≥+5; guess was +9). Both seeds pass alone (+10.0, +7.8). Pooled items HG1 vs CV10 452/186. *(Review 2026-12-20: overstated as a headline — ~7.0 of the 8.9 comes from IN-6, selected on these items; never-trained 16 tasks +2.7. PAL weight was tuned in exploratory analysis on the same items.)*
- **H2 PASS:** HG − HB = **+4.0** (≥+3). Most of it is IN-6 (+11.9); OUT+NEW only +1.0. Mixing alone (HB − CV10) is +4.9.
- **H3 PASS:** NEW-10 HG1 − CV10 +4.1, HG2 +2.4 (both ≥ −1).
- **H4 PASS (narrowly):** OUT+NEW-16 HG − CV10 = **+2.7** (≥+2). Mostly from mixing (HB +1.7); training adds +1.0 there.
- Tokens per item at matched 10 generations: CV10 1910, HG 1810–1818 (no extra cost).
- Caveats: IN-6 was selected on these same held-out halves (inflates IN-6 and so ALL-22, not OUT/NEW). Per-task losses vs CV10:
  movie_recommendation −11, logical_five ~0, temporal −2; PAL parses a wrong option there and outvotes split CoT. One run, 2 training seeds.
- Reading: at equal generation count, voting CoT samples together with a label-free PAL-trained model's answers beats a pure CoT
  vote by +8.9 macro on 22 BBH tasks; on the 16 tasks the training never saw it is +2.7, of which about +1 is from training.
