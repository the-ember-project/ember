# m3-dpo-reg: was the m3-dpo-data collapse over-optimisation, and does more question data help once it is controlled?

**Why.** m3-dpo-data (#52): MIXR-DPO on all 7473 GSM8K-train q (4573 pairs, 286 steps) *collapsed* to 62% greedy
(−8 vs BASE): 35% of test answers ran into the 512-token cap with verbose self-revision, final DPO log-ratio margin
13–15 vs 2–4 for the 3000-q arms (113 steps, +2.4/+3.5). Data and steps were confounded. m3-dpo-iter round 2 also
showed 2–3× larger margins and lost accuracy. If the recipe (lr 5e-5, β 0.1, 1 epoch) simply over-optimises past
~120 steps, then both "more data" (M5) and "more rounds" (M6) need a gentler update, and data may still help. This is
the known DPO length-exploitation / over-optimisation failure (Park et al. 2403.19159; Rafailov et al. 2406.02900),
here measured at 1.5B with self-labels.

**Design.** One Modal L4 job, recipe = m3-dpo-data (Qwen2.5-1.5B-Instruct, new generation over all 7473 train q:
greedy + 7 CoT, greedy + 4 PAL at T=0.8; MIXR pairs, ≤2/q, E = min over MIXR/COT arms; LoRA r16, β 0.1, α 1, 1 epoch,
linear decay, reference = BASE). Train seeds 7081/7082 (fresh). Arms, 2 seeds each:
- **S** (control): first 3000 q, lr 5e-5 (≈1800 pairs, ≈113 steps) — the recipe that gave M3.
- **M** (data, steps-matched): all 7473 q, pairs subsampled to S's count (`--cap_like 3000`), lr 5e-5.
- **R** (data, update-matched): all 7473 q, all pairs (≈4570, ≈286 steps), lr 2e-5 (lr × steps ≈ S's).
- Soups SOUPS, SOUPM, SOUPR (exact 2-seed LoRA-delta means). Greedy eval of BASE + 9 arms on the full GSM8K test
  (n=1319, max_new 512), with per-item token counts.
Time guard (JOB_MIN 245): one seed of each arm first; R2 is skipped if the job runs late (then R1 is judged alone).

## Prediction (written #52, before any run)
Paired exact sign tests on the full test; "cap hits" = answers with ≥510 generated tokens.
- **R1 (data at matched update budget):** mean(R) − mean(S) ≥ +1.0 and each R seed > mean(S). Predicted +0.5 (P ≈ 35%).
- **R2 (data at matched steps):** mean(M) − mean(S) ≥ +1.0. Predicted +0.3 (P ≈ 25%).
- **R3 (collapse avoided):** every M and R seed has ≤ 65 cap hits (≤ 5%) and greedy > BASE. Predicted PASS (P ≈ 70%).
- **R4 (replication):** mean(S) − BASE ≥ +2.0 with each S seed p < .05. Predicted +3.0, PASS (P ≈ 65%).
- **R5 (soup as insurance):** in each family, SOUP ≥ best ingredient − 0.5. Predicted 2 of 3 families pass.
- Exploratory: final log-ratio margins (predicted S, M ≈ 2–4; R ≤ 6); mean tokens per answer per arm.
- Validity: BASE 68–72; parsed ≥ 99%; M seeds' E = S seeds' E; R seeds' E ≥ 3500.
Reading: R1 PASS → the collapse was the update size, not data; scale data with lr scaled, and retry M6 (iteration)
with a gentler round 2. R1 FAIL with R3 PASS → one label-free round saturates at ~+3–4 whatever the data; M5/M6 need a
different signal (teacher text, harder questions). R3 FAIL on R → long training itself causes verbosity at any lr;
next try a length-normalised or length-penalised preference loss.

## Run
`run.py 255` on Modal. CPU smoke (0.5B, HF backend, tiny sizes) of gen/train S,M,R/soup/eval, #52. **Back →** `python experiments/m3-dpo-reg/analyze.py`.

## Results (Modal L4, 217 min, $4.26; analysed #53) — confirmatory against the prediction above
Full GSM8K test, n=1319, greedy, max_new 512. Cap hits = answers ≥510 tokens. Final margin = DPO log-ratio margin (last 40 micro-steps).

| arm | acc | Δ BASE (fixed/broken, p) | cap hits | mean tok | steps | final margin |
|---|---|---|---|---|---|---|
| BASE | 69.67 | – | 14 | 224 | – | – |
| S1 | 66.03 | −3.64 (137/185, p=.009) | 198 | 279 | 114 | 5.3 |
| S2 | 68.99 | −0.68 (148/157, p=.65) | 119 | 271 | 114 | 4.4 |
| M1 | 67.85 | −1.82 (p=.19) | 99 | 277 | 114 | 6.8 |
| M2 | 70.20 | +0.53 (p=.72) | 48 | 249 | 114 | 1.9 |
| R1 | 73.46 | +3.79 (161/111, p=.003) | 83 | 266 | 289 | 5.0 |
| R2 | 71.04 | +1.36 (p=.33) | 108 | 271 | 289 | 7.3 |
| SOUPS / SOUPM / SOUPR | 67.10 / 72.18 / 71.04 | −2.58 / +2.50 / +1.36 | 157 / 61 / 103 | | | |

- Validity: BASE 69.67 in range, parsed 100% — PASS. E (S, M) = 1812; R E = 4610 — PASS.
- **R1 PASS as written** (mean(R)−mean(S) +4.74; R1−S1 +7.43 p=4e-9, R2−S2 +2.05 p=.07). **R2 PASS as written** (+1.52; neither seed pair p<.05).
- **R3 FAIL**: every M/R seed has 48–108 cap hits (bar ≤65), and M1 < BASE.
- **R4 FAIL**: the S control did *not* replicate (−3.64, −0.68; prior S-recipe seeds were +1.7…+5.3).
- R5: 1 of 3 families pass (SOUPM +1.97 over best; SOUPS −1.90, SOUPR −2.43 vs best). Soup did not insure here.

**Reading (honest).** R1/R2 pass because the control collapsed partially, not because the data arms beat the recipe's
usual level: R seeds (73.5, 71.0) sit inside the range of 9 earlier S-recipe seeds (71.4–75.0, mean ≈73.3, other jobs,
different BASE runs). So "more question data helps once the update is matched" is **not** supported in substance.
What the run does show: **verbosity drift (self-revision loops into the cap) strikes the standard 3000-q recipe too**,
seed- and sample-dependently, and lowering lr only partly contains it at full data.

**Exploratory (cross-job, 15 trained single arms from m3-soup-anchor, m3-dpo-data, m3-dpo-reg):** gain over BASE vs
cap hits, Spearman ρ = −0.83 (p=1e-4); excluding the two collapsed L arms ρ = −0.75 (p=.003), fit gain ≈ +3.8 − 0.036 ×
cap hits (≈ one item lost per two cap hits beyond the answer itself). Capped answers are long self-revision loops
("But the correct interpretation ... The correct answer is ..."), and their last-number prediction is usually wrong.
Next: m3-dpo-len (length-safe preference pairs).
