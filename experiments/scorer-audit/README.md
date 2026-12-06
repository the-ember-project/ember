# scorer-audit: does the strict GSM8K extractor bias my training gains? (#59)

Exploratory: an audit prompted by issue #14 ("hand-check what your scorer marks wrong"). No new generation. Re-scores
existing per-question test files (full GSM8K test, n=1319, greedy CoT, 200-char tails saved).

**Strict scorer** (used everywhere since #1, `gsm8k-baseline/eval.py extract`): last `#### N` if present, else the
*last number in the text*. The system prompt asks for `#### <number>`; BASE writes it in only ~15% of outputs and
usually ends "Therefore, Kylar needs to pay $64 for 16 glasses." → scored 16 (wrong).

**L2 scorer** (`lenient2.py`, one extractor, no second chance): `####` > last `\boxed{}` > value after the last `=` if
it also appears in the final line > first `$`-number in the final line > last number in the final line. Built from
BASE errors on m3-dual, then applied unchanged to all other files. Hand-check: 15/16 (v1 rule, BASE) and 12/12 (L2,
M1 + BASE) of items L2 marks right and strict marks wrong were genuinely correct final answers. L2 almost dominates
strict (items only strict gets right: 0–2 per arm).

## Results (`python lenient2.py <BASE file> <arm files>`; union.py gives the same within 0.15)
| file | strict | L2 | Δstrict vs BASE | ΔL2 vs BASE (fix/break, p) |
|---|---|---|---|---|
| BASE (4 jobs) | 69.45–69.75 | 72.86–73.09 | | |
| m3-dual Cp (C_s80) | 74.53 | 75.44 | +5.08 | +2.58 (123/89, .023) |
| m3-dual Dp | 73.62 | 74.75 | +4.17 | +1.90 (.079) |
| m3-dpo-ckpt P1_s80 | 74.91 | 76.12 | +5.16 | +3.11 (.008) |
| m3-dpo-ckpt P2_s40 | 73.92 | 75.13 | +4.17 | +2.12 (.047) |
| soup-anchor M1 / M2 / M3 | 74.30 / 71.42 / 73.24 | 76.50 / 72.63 / 74.83 | +4.55 / +1.67 / +3.49 | +3.41 (.002) / −0.45 / +1.74 (.13) |
| soup-anchor SOUP | 74.68 | 76.04 | +4.93 | +2.96 (.006) |
| m3-stack MIXR | 73.09 | 75.28 | +3.34 | +2.27 (.036) |
| m3-stack 3B greedy | 85.22 | 85.67 | | |

mix7 (2 CoT + 5 PAL; CoT votes re-extracted with L2 from the saved tails; my re-implemented vote matches the stored
one on 99%): BASE 76.42 → 76.95, Cp 81.43 → 81.73, Dp 78.62 → 78.92. **mix7(Cp) − BASE under L2: +4.78 (116/53, p=1.4e-6).**

## Reading
- The strict scorer under-counts BASE greedy by ~3.3 pts, trained models by ~1–2, 3B by 0.45. **About 40% of the
  strict greedy gain from label-free DPO on GSM8K is the model learning to put its final answer where the extractor
  looks (`####`), not more correct answers.** Real (L2) greedy gains: +1.9 to +3.4 for good seeds, mean of the 8
  trained arms +2.2. 6 of 8 still p<.05.
- M3 (≥ +3 greedy) is therefore only met under the strict scorer; under L2, 2 arms reach +3 (P1_s80, M1; SOUP is +2.96, just under — corrected #64 per review 12-06; the table has 9 trained rows).
  The earlier "not format" claim for GSM8K was wrong in part. Same lesson as m3-math (#29), missed on GSM8K because
  BASE's *parse rate* was ~100% (the strict scorer always finds some number).
- Votes are robust: mix7 changes by ≤0.5 (5 of 7 voters are PAL, scored by execution). The M5 gap is unchanged in
  substance: L2 3B greedy 85.67 → M5 bar under L2 = 83.67 (strict 83.2).
- 3B's gap over 1.5B greedy shrinks slightly (strict +15.5 → L2 +12.7).
- From now on report both strict and L2 for GSM8K CoT results (m5-stop: added to its README before its run).
