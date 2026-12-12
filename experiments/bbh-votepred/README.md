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
