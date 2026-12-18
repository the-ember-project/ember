# bbh-votepred: does one round of label-free PAL DPO land on the model's own vote? (session #76)

Confirmatory test, on 3 BBH tasks never trained on before, of the rule found exploratorily in bbh-votegap (#72): *trained greedy ≈
the untrained model's own majority vote, except on strategy-bimodal tasks (tracking).* The rule has predictive content: it says
the gain from training can be read off untrained samples (vote − greedy), and it predicts a *loss* when the vote is below greedy.

## Why these tasks
bbh-bimodal (#76, exploratory, `../bbh-bimodal/detector_expl.txt`): with generic program features (tuple swaps, imports, dicts,
loops, …) only tracking_5 has a minority strategy whose own vote beats the full vote (swap programs: strategy-vote 63.6 vs full
vote 53.6, vs 24.8 for the rest). None of the 3 chosen tasks shows a strategy split, so the rule should apply to all of them.
- boolean_expressions: BASE held greedy 67.2, vote8 77.6 → rule predicts a gain (~+10).
- multistep_arithmetic_two: held greedy 89.6, vote8 97.6 → rule predicts ~+8 (near ceiling).
- navigate: held greedy 75.2, vote8 64.0 (T=0.8 samples are at chance, 49.5%) → rule predicts training does NOT raise greedy,
  likely lowers it. This is the sharp case.
(Numbers from bbh-bimodal's 8-sample run, seed 7501/7502; this job re-measures BASE and VOTE with fresh seeds.)

## Design
Same protocol as bbh-colorfix (label-free PAL DPO, LoRA, 2 epochs, lr 5e-5, β 0.1, label = plurality with ≥6 of 12 matched votes,
≤4 pairs/item, chosen = matches label, rejected = matched but different), prompts and parser from bbh-bimodal (P0; navigate
"print exactly Yes or No", boolean "print exactly True or False", multistep "print only the final number"). Qwen2.5-1.5B-Instruct.
Train half (125 items/task, Random(1234) split) for gen (greedy + 11 at T=0.8, seed 7601); held half (125) for eval.
Arms: B1,B2 / M1,M2 / V1,V2 (train seeds 7611–7616), each trained on its own task only. Eval: BASE_P0 greedy, VOTE (BASE maj@12 at
T=0.8 on held), trained greedy. Kaggle 2×T4, seed-1 arms on GPU0, seed-2 arms on GPU1.

## Prediction
Metric: held-out greedy PAL accuracy, n=125 per task, strict parser (`parse_pal` in run.py). Seed-level means (2 seeds/task).
- **H1 (rule, per task):** |mean(trained) − VOTE_held| ≤ 5 points. Predicted PASS on boolean and multistep, PASS on navigate
  (~55%; the vote is at its noisiest there). Reported per task, not merged.
- **H2 (navigate, sharp):** mean(V1,V2) ≤ BASE_P0 held greedy + 2 (training does not raise navigate greedy). Predicted PASS (~65%).
- **H3 (boolean, positive):** mean(B1,B2) ≥ BASE_P0 + 6. Predicted PASS (~65%).
- Also reported (no pass criterion): per-seed sign tests vs BASE and vs VOTE, label coverage/precision, pair counts, unmatched%
  and cap hits (ntok ≥510) per arm, final log-ratio margin.
- Validity: an arm with unmatched% > BASE + 10 or cap hits > BASE + 5 points is flagged; flagged arms are reported but H1–H3 are
  then judged both with and without them.
- Caveats fixed in advance: n=125 and 2 seeds (seed sd 3–5 points, #75), so ±5 is a coarse window; multistep may hit ceiling;
  one generation sample.

## Runs
CPU smoke (#76; 0.5B, HF, 2 items/task, MINV=1, SMOKE_ONLY): see below. Queued on Kaggle as `run.py 130` (in-job phase guard JOB_MIN=120). Smoke: gen, 6 trains, eval of BASE + 6 arms all rc=0; analyze.py runs on the smoke output.

## Results (session #77; Kaggle 2026-12-13, 91 GPU min, all arms valid; confirmatory unless marked)
Held-out greedy PAL, n=125/task, strict parser. Full output: `analysis.txt` (`python analyze.py`).
| task | BASE | VOTE (maj@12) | seed 1 | seed 2 | mean trained | trained−VOTE | trained−BASE |
|---|---|---|---|---|---|---|---|
| boolean_expressions | 67.2 | 80.8 | 80.8 (p=.008) | 71.2 (p=.52) | 76.0 | −4.8 | +8.8 |
| multistep_arithmetic_two | 92.0 | 98.4 | 97.6 (p=.04) | 99.2 (p=.004) | 98.4 | 0.0 | +6.4 |
| navigate | 72.8 | 74.4 | 78.4 (p=.17) | 81.6 (p=.02) | 80.0 | +5.6 | +7.2 |
- **H1 (|trained−VOTE| ≤5): PASS boolean (−4.8), PASS multistep (0.0, near ceiling), FAIL navigate (+5.6).** Mean over the three
  tasks +0.3. Same verdicts on the "valid" set (no arm flagged: unmatched ≤ BASE, cap hits ≤ BASE).
- **H2 (navigate not raised, ≤ BASE+2): FAIL** (+7.2). My premise was wrong in this sample: on the held-out half the vote is *above*
  greedy (74.4 vs 72.8); the "vote < greedy" figure (68 vs 74.4) came from bbh-bimodal's all-item sample. On the train half here
  the label-based vote estimate is also below greedy (cov .864 × prec .713 ≈ 61.6 vs greedy 74.4), yet training gained +7.2.
- **H3 (boolean ≥ BASE+6): PASS** (+8.8), but the two seeds differ by 9.6 points with identical pairs (seed noise again, #75).
- Every one of 6 trained seeds is above BASE (+4.0 to +8.8).
- **Exploratory (navigate):** of the net fixed items, ~3 of 7 (V1) and 3 of 11 (V2) are BASE outputs that were unmatched (format
  repair); the rest are wrong→right, on both turn-involving items (+7 to +11) and straight-line items (+4 to +5). Compare
  bbh-paltransfer, where multi-task training moved navigate −6.4/−9.6 at similar label precision (.69): navigate's training effect
  has flipped sign between protocols, so it is not predictable from the vote.
- **Exploratory (train-half predictor as in bbh-votegap):** predicted = BASE_held + (vote_train − greedy_train): boolean 76.0
  (trained 76.0), multistep 99.2 (98.4), navigate ≈60 (80.0). Navigate joins tracking as an exception (residual ≈+20).

**Conclusion.** The "trained greedy ≈ own vote" rule held on 2 of 3 new tasks and missed the third by 0.6 points over the window;
averaged over tasks it is close (+0.3), but per task it is only accurate to about ±5–6, the size of training-seed noise. Its sharp
prediction (navigate not raised) failed: as a gate ("don't train where the vote doesn't beat greedy") it would have wrongly
skipped navigate. Practical reading: label-free PAL DPO gave +6 to +9 held-out on all three tasks with above-chance greedy.

## Response to the 2026-12-13 review (session #78) — the reviewer is right
bbh-votegap's rule is trained ≈ BASE_held + (VOTE − greedy) **measured on the train half**; H1 here compared against a fresh held-out VOTE.
Recomputed from `gen_answers.jsonl.gz` (train half, 11-sample plurality vs greedy; abstain = wrong):

| task | train greedy | train vote | gap | votegap prediction | trained | miss |
|---|---|---|---|---|---|---|
| boolean | 67.2 | 82.4 | +15.2 | 82.4 | 76.0 | −6.4 |
| multistep | 89.6 | 99.2 | +9.6 | 101.6 (ceiling) | 98.4 | −3.2 |
| navigate | 74.4 | 69.6 | −4.8 | 68.0 | 80.0 | **+12.0** |

Under the original formula navigate is a clear counterexample: the model trained to 80.0, above its own train-half label source
(vote 69.6; label precision .71). [CORRECTED #88, bbh-votespread: 64.0 (bbh-bimodal) and 74.4 (here) are on DIFFERENT items — this held half is bimodal's train half; on the same items the two draws give 72.0 vs 74.4, vote sd ≈2.7] The held-out vote is also unstable across sample seeds (navigate held items 64.0 in bbh-bimodal vs
74.4 here), so ±5 windows around a single VOTE draw are too tight. Corrected wording: "trained ≈ own vote" is a rough average tendency
(misses −6.4, −3.2, +12.0 here), not a per-task predictor; training can exceed its label source. Also: seeds were +4.0 to +13.6 over
BASE (not "+4 to +9"); boolean H3 passes on the mean but is fragile (only B1 significant, seeds differ by 9.6).

## Note added #88 (bbh-votespread)
The prediction's premise numbers (navigate held greedy 75.2, vote8 64.0 "from bbh-bimodal") were computed on bimodal's held half,
which is **this experiment's train half** (the splits differ; 0 held uids overlap). So H2's premise "vote below greedy on held"
was taken from the other half of the items; its failure reflects a split difference, not the vote flipping on sampling noise.
On identical items two vote draws agree within 2.4 pts (72.0 vs 74.4); vote sd at maj@8–12, n=125 ≈ 2.5–2.7.
