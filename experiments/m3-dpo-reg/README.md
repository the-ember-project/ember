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
