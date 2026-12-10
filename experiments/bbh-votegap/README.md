# bbh-votegap — does label-free PAL DPO lift greedy only up to the model's own vote? (cross-experiment)

Exploratory: re-analysis of saved outputs from bbh-paltrain, bbh-palnew, bbh-palcount, bbh-colorfix (no new compute), to
find a single rule for when and how much label-free single-task PAL DPO helps Qwen2.5-1.5B on BBH.

## Method
Per (task, prompt): untrained greedy and plurality vote of the 11 T=0.8 samples on the train half (saved gen rows; scoring uses
gold, so this is a *label-using* descriptor); held-out BASE greedy and trained greedy (mean of 2 seeds). Predicted trained level
= BASE_held + (vote − greedy)_train. `votegap_expl.py` → `votegap_expl.json`. colored_objects rows from palcount/paltransfer are
excluded (parser bug); colorfix's fixed-parser row is used.

## Results (exploratory)
| task / prompt | greedy_tr | vote_tr | gap | BASE_held | pred | trained_held | gain | trained − pred |
|---|---|---|---|---|---|---|---|---|
| tracking 3 obj P0 | 72.0 | 68.8 | −3.2 | 65.6 | 62.4 | 81.6 | +16.0 | **+19.2** |
| tracking 5 obj P0 | 41.6 | 65.6 | +24.0 | 44.8 | 68.8 | 88.0 | +43.2 | **+19.2** |
| tracking 7 obj P0 | 40.8 | 65.6 | +24.8 | 24.8 | 49.6 | 92.8 | +68.0 | **+43.2** |
| web_of_lies P0 | 53.6 | 52.8 | −0.8 | 49.6 | 48.8 | 49.6 | 0.0 | +0.8 |
| object_counting P0 | 34.4 | 72.0 | +37.6 | 29.6 | 67.2 | 74.8 | +45.2 | +7.6 |
| geometric_shapes P0 | 10.4 | 15.2 | +4.8 | 6.4 | 11.2 | 13.6 | +7.2 | +2.4 |
| dyck P0 | 0.0 | 1.6 | +1.6 | 1.6 | 3.2 | 1.6 | 0.0 | −1.6 |
| counting N (palcount) | 61.6 | 70.4 | +8.8 | 64.0 | 72.8 | 78.8 | +14.8 | +6.0 |
| counting N (colorfix) | 61.6 | 73.6 | +12.0 | 64.0 | 76.0 | 74.8 | +10.8 | −1.2 |
| colored P0 (colorfix) | 65.6 | 74.4 | +8.8 | 55.2 | 64.0 | 61.2 | +6.0 | −2.8 |

- Pearson(gap, gain) = 0.82, Spearman 0.67 over 10 rows (rows are not independent: 3 tracking sizes share a training run).
- **On the 7 non-tracking rows trained greedy lands near the untrained vote level** (trained − pred from −2.8 to +7.6, mean +1.6).
  This matches GSM8K, where round-1 and round-2 training saturate near the own vote (M6 failures), and the "sharpening" view in the
  literature (TTRL extinction window 2605.19444).
- **Tracking is the exception: +19 to +43 beyond the vote.** `strategy_tracking_expl.py/.txt` splits greedy programs into
  DELEGATE (any tuple swap `A, B = B, A`, so the interpreter does the tracking) vs MANUAL (model writes post-swap values itself):
  BASE held: DELEGATE 206/375 items at 68.0% vs MANUAL 169 at 17.2%. Trained S1/S2: 99% DELEGATE at 88%. So tracking is
  *strategy-bimodal*: a reusable strategy that is ~50 points more accurate is used about half the time, and the vote (which mixes
  both strategies' answers) undersells it. Training switches the policy to that strategy and then also sharpens it (68 → 88).
- Working rule (exploratory, to be tested): **label-free DPO gain ≈ own-vote gap, unless a much more accurate strategy is
  present in a large minority of samples, in which case the ceiling is that strategy's accuracy (or higher).**

## Caveats
Post-hoc, 10 rows from 4 experiments, gap uses gold labels, one gen sample per row. Confirmatory test: see `../bbh-iter/`.
