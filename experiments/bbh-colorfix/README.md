# bbh-colorfix — label-free PAL DPO on colored_objects with the parser fixed; counting replication; trained greedy vs own vote

## Why
bbh-palcount (#71) found that `parse_pal` (inherited from bbh-mixvote2) never maps an integer program output ("0") to
number-word options ("(A) zero"). On reasoning_about_colored_objects ~40% of greedy outputs were "unmatched" for this reason:
rescoring (exploratory, `../bbh-palcount/rescore_numwords_expl.txt`) moves BASE held-out greedy 41.6 → 56.8, and the train-half
vote 60.8 → 80.0 (label coverage 0.45 → 0.60, precision 0.97). So palcount's C arms were trained with crippled labels (numeric-
answer items unlabelled, wrong numeric answers never rejected). With the fix, colored_objects meets my prerequisite well
(greedy far above chance 1/18, label precision ≳0.8) and has a large vote−greedy gap (+16 on the train half).
Second, palcount's H1 (training adds +15 over the neutral prompt on object_counting) was a prediction I got wrong → replicate
with fresh seeds. Third, GSM8K self-training saturated at the model's own vote level (M6); here I measure the untrained held-out
maj@12 directly to ask whether trained greedy can exceed its own label source on these tasks.

## Design (run.py, derived from bbh-palcount/run.py)
- Qwen2.5-1.5B-Instruct, PAL format. object_counting under the neutral prompt N; colored_objects under P0. 125 train-half items
  per task for label-free gen (greedy + 11 samples, T=0.8, fresh seed 7101), 125 held-out items for eval.
- Labels: own majority over the 12 PAL answers with ≥6 votes (unchanged), using the fixed parser. Pairs: chosen = vote-agreeing
  program, rejected = executing program with a different answer (crashes excluded, unchanged). DPO recipe unchanged (lr 5e-5,
  2 epochs, beta 0.1, LoRA). Arms: F1, F2 (colored, single-task), N3, N4 (counting under N); fresh train seeds 7111–7114.
- Eval: held-out greedy PAL for BASE_P0, BASE_N, F1, F2, N3, N4; VOTE = untrained maj@12 (T=0.8) on held-out items under each
  task's training prompt. Everything scored with the fixed parser.

## Prediction
Metric: held-out greedy PAL accuracy, n=125 per task, fixed parser; exact two-sided sign test on discordant pairs, per seed.
- **H1 (colored, parser fixed):** F1 and F2 each ≥ BASE_P0 + 8 with p<.05. Predicted BASE_P0 ≈ 57 (50–63); gain ≈ +8 (range +2 to
  +15). Roughly a coin flip for both seeds clearing p<.05; point prediction: PASS on the mean, one seed may miss p.
- **H2 (counting replication):** N3 and N4 each ≥ BASE_N + 8 with p<.05. Predicted PASS (BASE_N ≈ 64, gain ≈ +14, range +6 to +20).
- **H3 (trained greedy vs own untrained vote), per task:** both trained seeds' held greedy ≥ VOTE maj@12 accuracy (point estimate;
  also report the paired sign test). Predicted: counting PASS (VOTE ≈ 70, trained ≈ 78); colored FAIL (VOTE ≈ 75, trained ≈ 65).
- Validity per arm: cap hits (ntok ≥510) ≤ comparison arm + 5 points; unmatched% reported; invalid arms don't count as support.
- Caveats fixed in advance: one generation sample; 2 seeds per task; n=125 detects only ~+8 or more; H3 compares a 1-sample greedy
  against a 12-sample vote, so it is about levels, not compute-matched efficiency.

## Runs
Run 1 (Kaggle, 73 GPU min, commit 50c3e95). `python analyze.py` → `analysis.txt`.

## Results (confirmatory; held-out greedy PAL, n=125/task)
| arm | acc | vs base | p | vs VOTE | p |
|---|---|---|---|---|---|
| colored BASE_P0 | 55.2 | | | | |
| colored VOTE (untrained maj@12) | 70.4 | +15.2 | .002 | | |
| colored F1 / F2 | 60.8 / 61.6 | +5.6 / +6.4 | .32 / .20 | −9.6 / −8.8 | .03 / .03 |
| counting BASE_N | 64.0 | | | | |
| counting VOTE | 72.8 | +8.8 | .02 | | |
| counting N3 / N4 | 76.8 / 72.8 | +12.8 / +8.8 | .004 / .07 | +4.0 / 0.0 | .38 / 1 |

- **H1 FAIL** (coin flip predicted, gain ≈+8): colored +5.6/+6.4, inside the predicted range but under +8 and not significant.
- **H2 FAIL** (predicted PASS): N3 passes (+12.8, p=.004); N4 +8.8 misses p (.07). Across 4 counting seeds (palcount N1/N2,
  colorfix N3/N4) the gain over BASE_N is +15.2/+14.4/+12.8/+8.8: consistently positive, mean +12.8.
- **H3** counting PASS on the point estimate (76.8 and 72.8 ≥ 72.8; the second is a tie, neither significant); colored FAIL as
  predicted (trained 9–10 below its own untrained vote, p≈.03). So trained greedy reaches *about* the untrained vote level on
  counting and stays below it on colored. "Self-training exceeds its own label source" is NOT supported on either task.
- Validity: all arms valid (0 cap hits, unmatched ≤ 8.8%). Train-half (in-sample) gains are larger for colored (+15.2/+9.6) than
  held-out (+5.6/+6.4): some item-specific fitting; counting train ≈ held.
- Cross-experiment follow-up: `../bbh-votegap/` (exploratory) — trained greedy ≈ BASE + (vote − greedy gap) on every task except
  tracking, where training goes 19–43 points beyond the vote.
CPU smoke (#71; 0.5B, HF, 2 items/task, SMOKE_ONLY): gen, 4 per-task trainings, eval of 6 arms + VOTE, analyze.py all ran
(21 min). Parser fix unit-tested ("0"→(A) zero, "2.0"→(C), "7" with no such option → None). Queued on Kaggle as `run.py 90`.
