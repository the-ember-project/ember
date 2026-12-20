# bbh-hybrid-budget: how few generations does the CoT+trained-PAL hybrid vote need? (CPU, saved samples)

## Why
bbh-hybrid (#83) showed the 10-generation hybrid (7 BASE CoT samples + 3 answers from the label-free PAL-trained model G_s,
PAL weight 2) beats CoT maj@10 by +8.9 macro on 22 BBH tasks. A practical question for a cheap small-model method: does the
gain survive at small budgets, i.e. is a 2–4 generation hybrid already better than a 10-sample CoT vote? Answerable on CPU
from bbh-hybrid's saved outputs (run1-output/ + gpu-output/ CoT shards); no new generation. Only CV10 and the 10-gen arms
have been looked at; the smaller-budget numbers below have not been computed before this prediction was written.

## Design
Same items (22 tasks, held halves), same parsers/answers, same `vote()` (unparsed abstain; ties → first seen, CoT first).
Generations are taken in saved order (CoT samples 0..k-1; PAL greedy first, then PAL samples).
- **CVk** = plurality of the first k BASE CoT samples (k = 2, 4, 6, 10).
- **HGk_s** (s = G1, G2; HG = mean of the two), PAL answers weight 2:
  - HG2 = 1 CoT sample + PAL greedy  (≈ PAL greedy with CoT fallback on PAL abstention)
  - HG4 = 3 CoT samples + PAL greedy
  - HG6 = 4 CoT samples + PAL greedy + 1 PAL sample
  - HG10 = 7 CoT + 3 PAL (bbh-hybrid's arm, for reference)
- Metric: macro accuracy (each task weight 1) on ALL-22 and on the 16 never-trained tasks (OUT-6 + NEW-10). Mean tokens per item per arm.

## Prediction (written before computing any of the new arms)
- **P1:** HG4 − CV4 ≥ **+6** on ALL-22. Predicted PASS (~80%), guess +9.
- **P2:** HG4 − CV10 ≥ **+5** on ALL-22 (4 generations beat 10 CoT samples). Predicted PASS (~70%), guess +7.
- **P3:** HG2 − CV10 ≥ **0** on ALL-22. Predicted PASS (~65%), guess +4 (PAL format loses on text tasks; CoT fallback only when PAL abstains).
- **P4:** on OUT+NEW-16, HG4 − CV4 ≥ **+2**. Predicted ~55%, guess +2.5.
- Reported without criterion: all budgets per subset, per-seed values, pooled sign tests HG4 vs CV10, tokens.
- Caveats fixed in advance: IN-6 was selected on these held halves (inflates ALL-22, not OUT+NEW-16); one generation run,
  2 training seeds; same data already used for bbh-hybrid's H1–H4, so this is a re-analysis, not a fresh sample.

## Results
See `results.txt` and below.

### Pre-registered re-analysis (#89; labelled confirmatory, but weak: data already seen, PAL greedy accuracy/abstention known; `budget.py` → `results.txt`), 2662 items, 22 tasks, HG = mean of G1/G2
| macro | CV1 | CV2 | CV4 | CV6 | CV10 | HG2 | HG4 | HG6 | HG10 |
|---|---|---|---|---|---|---|---|---|---|
| ALL-22 | 39.7 | 40.0 | 43.3 | 45.9 | 47.4 | 53.3 | 50.8 | 55.6 | 56.3 |
| IN-6 | 38.9 | 39.1 | 44.0 | 49.1 | 51.3 | 74.9 | 65.8 | 75.7 | 76.8 |
| OUT+NEW-16 | 40.0 | 40.4 | 43.0 | 44.7 | 45.9 | 45.2 | 45.2 | 48.1 | 48.6 |
| tokens/item | 189 | 380 | 765 | 1147 | 1910 | 348 | 730 | 1083 | 1814 |

- **P1 PASS:** HG4 − CV4 = **+7.5** (seeds +7.8/+7.2; pooled items 380/172 and 349/158).
- **P2 FAIL:** HG4 − CV10 = **+3.4** (< +5; seeds +3.7/+3.1). Still positive (pooled 367/269 p=1e-4, 339/258 p=.001).
- **P3 PASS:** HG2 − CV10 = **+6.0** (seeds +6.5/+5.4) at 348 vs 1910 tokens per item. **But on the 16 never-trained tasks
  HG2 ties CoT maj@10 (45.2 vs 45.9, −0.7) at 1/5.5 the tokens; the whole +6.0 comes from IN-6 (+23.6 × 6/22), tasks selected
  on these same items** (review 2026-12-20).
- **P4 PASS (narrowly):** OUT+NEW-16 HG4 − CV4 = **+2.1** (seeds +1.7/+2.5).
- Per task (HG4 − CV4): big on IN-6 (+10 to +37), penguins +9.6, tracking_3 +23.6; losses movie_recommendation −7.6, others within ±2.

### Exploratory (`explore.py` → `explore.txt`, variants chosen after seeing the above)
- HG4 < HG2 is caused by the tie rule: when 2 of 3 CoT samples agree against PAL (weight 2), the tie goes to CoT (seen first). On IN-6
  CoT pairs are usually wrong. With PAL weight 2.5, HG4 = 54.1/52.9; 2 CoT + 2 PAL (w2) = 56.2/53.7, close to HG10 at ~40% of the tokens.
- PAL greedy alone is 43.7/41.4 macro (abstains on ~44% of untrained-task items); the CoT fallback is what makes HG2 work (+10 to +11).
- Reading: the trained PAL model's greedy answer with a CoT fallback is the cheapest strong config (+6 over CoT maj@10 at 1/5.5 the
  tokens). Keep the trained-PAL voter's weight strictly above any CoT pair it can tie with. Same data as bbh-hybrid; needs a fresh run to confirm the variants.

## Review response (2026-12-20, #92)
Accepted. Headline restated: the cheap hybrid's gain is on the trained tasks; on never-trained tasks it *ties* CoT maj@10
at 1/5.5 the tokens (a cost result, not an accuracy one). The 'confirmatory' label is downgraded to 'pre-registered
re-analysis of seen data'. Fresh test: bbh-hybrid-swap (P5 = never-trained tasks).
