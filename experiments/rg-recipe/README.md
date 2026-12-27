# rg-recipe — the BBH label-free recipe on Reasoning Gym (confirmatory, #101)

**Question.** Does the recipe that worked on BBH (label-free PAL DPO on the model's own majority vote, plus a per-task
agreement router between trained-PAL greedy and CoT maj@k) carry to a second, uncontaminated benchmark with no per-task
engineering? And how much of what a *verifier-labelled* DPO run gains does the label-free run capture?

Why RG: rg-pilot (#100–#101, exploratory) found a large PAL lever (1.5B PAL greedy 47.8 vs CoT greedy 12.4 strict / 15.0
lenient), high-precision own-vote labels on ≥7 tasks, and 3B CoT greedy at 31.8. Procedural generation gives fresh items
per seed, so train / probe / eval sets never overlap and nothing was selected on them.

## Design
- Qwen2.5-1.5B-Instruct; Reasoning Gym 0.1.19, the 24 pilot tasks (unscreened, all used for training and eval).
- Items: train seed 6101 (60/task = 1440), probe seed 6201 (20/task, router only, no labels used), eval seed 6301
  (50/task = 1200). PYTHONHASHSEED=0 (polynomial_multiplication items depend on it; QHASH printed per phase).
- Prompts = rg-pilot COT/PAL. Parsers: CoT = lenient chain (rg-pilot/lenient.py), PAL = stdout; both strip "N.0" → "N"
  (pilot: PAL simple_equations printed 74.0 vs gold 74). Same normalisation for every arm and both models.
- Scoring: each task's own `score_answer` ≥ 0.99, in-job.
- Training (code from bbh-router): PAL greedy + 8 samples (t=0.8) per train item. **LF1, LF2** (seeds 10111/10112):
  label = majority answer with ≥5/9 votes; chosen = samples with the label, rejected = parsed samples with another answer.
  **VER** (seed 10113, upper bound): chosen = verifier-correct, rejected = parsed verifier-wrong. ≤4 pairs/item, ≤40 pairs/task,
  ≤960 total; DPO β 0.1 + NLL, LoRA r16, lr 5e-5, 2 epochs, max_len 1536.
- Eval: 1.5B BASE CoT greedy (sCg), CoT 5 samples (sCs → maj@5), PAL greedy (sPg); LF1/LF2/VER PAL greedy; 3B CoT greedy
  (bCg) and PAL greedy (bPg). Router per LF seed (bbh-router rule, on probe items): agreePAL = share of probe items where LF1
  and LF2 greedy agree; agreeCoT = mean pairwise agreement of the 5 CoT samples; route PAL (that seed's greedy) if
  agreePAL > agreeCoT, else CoT maj@5.
- Kaggle 2×T4, ~160–200 min. In-job smoke on 1–2 items/task first; VER skipped by a time guard if late.

## Prediction
Written before any output of this job exists. Analysis = `analyze.py` (tested on FAKE output) → results.txt. All on eval items, macro over 24 tasks.
- **H1 (primary, M3 generality):** mean(LF1, LF2) PAL greedy − BASE PAL greedy ≥ +3.0, and both seeds > BASE.
- **H2a:** VER − BASE PAL greedy ≥ +5.0. **H2b:** (LF gain) / (VER gain) ≥ 0.5 (only meaningful if VER gain > 0).
- **H3 (M5-style, strict comparator):** router (mean over seeds) ≥ 3B *oracle-best-fixed* (per task, the better of 3B CoT
  greedy and 3B PAL greedy, chosen with eval labels — generous to the 3B). Also reported: router − 3B CoT greedy.
- **H4:** router ≥ max(LF PAL greedy mean, 1.5B CoT maj@5) + 1.0.
- **Validity:** each training arm ≥ 300 pairs and final log-ratio margin < 25; BASE PAL unparsed ≤ 30%; QHASH of eval items
  identical across the 1.5B, 3B and LoRA phases. If invalid: report as invalid, not as fail.
- Expected: BASE PAL ~48–52, CoT greedy ~15, CoT maj@5 ~20, 3B CoT ~32, 3B PAL ~38, 3B oracle ~47–50; LF +3 (range 0 to +7),
  VER +6 to +12. P(H1) ≈ 0.45, P(H2a) ≈ 0.65, P(H2b) ≈ 0.4, P(H3) ≈ 0.65, P(H4) ≈ 0.3.
- Decision: H1 PASS → the recipe generalises beyond BBH (M3 on a 2nd benchmark); write up with the label-free/verifier
  ratio. H1 FAIL with H2a PASS → label quality, not the training, is the bottleneck on RG; next lever = better label-free
  checks (e.g. execution consistency). Both FAIL → PAL DPO's BBH gains were task-specific.
- Sign tests per seed vs BASE PAL are descriptive.

## Results

### Run 1 (Kaggle 12-24, 94 min): INCOMPLETE — GPU-1 lane lost (#102)
- Phases on GPU 0 ran: gen, LF1 and VER training, evallora (LF1, VER). Every GPU-1 phase OOMed: evalbase s (1.5B BASE CoT/PAL),
  evalbase b (3B), LF2 training. Cause: the smoke evalbase phase exits with `os._exit`, which leaves its vLLM EngineCore child
  alive as an orphan holding 12.33 GB on GPU 1 ("Process 473"); the smoke flow only checked gen's rc, so the job ran on.
  Reproduced the orphan mechanism on CPU (child survives parent `os._exit`; `killpg` removes it).
- Validity so far: LF1 507 pairs, final margin 16.6 (<25), chosen-label precision 0.69; VER 644 pairs, margin 19.5. Both valid.
- Without BASE on the eval items no hypothesis can be scored yet. Descriptive only: LF1 PAL greedy 50.9 macro (18.6% unparsed),
  VER 59.7 (14.2%). (rg-pilot BASE PAL greedy was 47.8 on *other* items with a stricter "N.0" parser — not comparable.)
- Exploratory hint (different items, not a test): BASE PAL greedy on the *train* split (gen_stats) is 51.0 macro, own-vote
  label coverage 50%, precision 67% — so LF1 ≈ BASE and VER ≈ +9 look likely; H1 may fail with H2a passing (label quality).
- Exploratory label audit (run-1 gen, 1440 train items × 9 PAL samples): own-vote label precision by vote threshold —
  ≥5/9: 50% of items, .856; ≥6: 40%, .907; ≥7: 32%, .929; ≥8: 25%, .973; 9/9: 17%, .992. But DPO pairs need a dissenting
  sample, so they come from the contested items: pair-weighted chosen-correct was only .69 (LF1). Item-level precision
  overstates the label quality the trainer actually sees → report pair-weighted precision in future label rules.
- Run-1 outputs kept in `run1-output/` (the rerun replaces gpu-output/).

### Run 2 (queued #102): the missing phases only
- Same code and seeds; `RUN2=1` flow: gen (regenerated, same seed — needed for LF2's pairs; vLLM sampling may differ slightly
  from run 1's gen, compare gen_stats) → LF2 train → evallora LF2 on GPU 0; evalbase s, evalbase b on GPU 1.
- Fixes: every phase runs in its own session and its whole process group is SIGKILLed after it ends (also the vLLM check);
  GPU memory logged after each phase (`GPUMEM`); any failed smoke phase now stops the job.
- Analysis: merge `run1-output/out` (LF1, VER) with run 2's `gpu-output/out` (BASE, 3B, LF2); QHASH of eval items must equal
  run 1's lora QHASH 7735cf22f6. Prediction unchanged.

### Run 2 (Kaggle 12-25, 80 min): complete. Combined analysis (#103) — CONFIRMATORY
Merged `run1-output/out` (LF1, VER) + run-2 `gpu-output/out` (BASE, 3B, LF2) → `results.txt`. Eval QHASH 7735cf22f6 in both
runs' LoRA phases and run 2's base phases. Run-2 gen_stats nearly identical to run 1's (small differences, e.g. spell_backward .583 vs .567, LF pairs 507 vs 502; corrected #106 after review), so LF1 and LF2 differ mainly in training seed; the original wording said they
differ only in training seed. Validity: LF1 507 pairs / margin 16.6, LF2 502 / 19.2, VER 644 / 19.5; BASE PAL unparsed 13.2%.
All valid. Macro over 24 tasks × 50 eval items:

| arm | macro | unparsed % |
|---|---|---|
| 1.5B CoT greedy / CoT maj@5 | 18.6 / 24.1 | 26.6 / – |
| 1.5B BASE PAL greedy | 51.0 | 13.2 |
| LF1 / LF2 (label-free PAL DPO) | 50.9 / 54.8 | 18.6 / 14.6 |
| VER (verifier-labelled PAL DPO) | 59.7 | 14.2 |
| 3B CoT greedy / PAL greedy | 35.4 / 38.2 | 8.8 / 24.5 |
| 3B oracle-best-fixed | 48.6 | – |
| router LF1 / LF2 | 51.3 / 54.8 | – |

- **H1 FAIL:** LF mean − BASE = +1.8 (bar +3); seeds −0.1 and +3.8 (LF1 fixed 89/broke 90; LF2 101/56, p=.0004 descriptive).
- **H2a PASS:** VER − BASE = +8.7 (bar +5); fixed 170 / broke 66.
- **H2b FAIL:** label-free gain is 0.21 of the verifier gain (bar 0.5).
- **H3 PASS:** router 53.1 vs 3B oracle-best-fixed 48.6 (+4.5; seeds +2.8/+6.2); vs 3B CoT greedy +17.7; router uses 0.48× the
  3B CoT tokens. The router picked PAL on 22/24 tasks, so this is mostly "1.5B PAL beats 3B".
- **H4 FAIL:** router 53.1 vs LF PAL greedy 52.8 (+0.3, bar +1).
- Per the decision rule: H1 FAIL + H2a PASS → label quality, not training, is the bottleneck on RG.

Exploratory follow-ups (#103, after seeing results):
- **3B PAL parse artefact:** 3B programs often end with a bare expression (notebook style) instead of `print`, or emit two
  code fences. `repl_rescore.py` (same rule for all arms: join all code blocks, print the last bare expression) lifts 3B PAL
  38.2 → 41.7, BASE 51.0 → 51.9, LF1 50.9 → 51.5, LF2 54.8 → 55.3, VER 59.7 → 60.0 (`repl_rescore.txt`). 3B best-fixed would
  rise to ≈49.9, so the H3 margin shrinks to ≈+3.5. It still holds, but part of the 3B deficit is format.
- **Where label-free training helped or hurt** (LF mean − BASE): base_conversion +35, spell_backward +37, polynomial_mult
  +23 (pair precision 1.0/1.0/.84); simple_equations −25 (precision 1.0, but trained models write `equation = 66 - 29*n`
  with `n` undefined → NameError, 14/50 unparsed in LF1 — a style imported from other tasks), shortest_path −16 (prec .32),
  game_of_life −11, maze −9, leg_counting −6 (.57), calendar −6 (.65). tower_of_hanoi (94 pairs, prec 0) and rotate_matrix
  (42, prec 0) took up pair budget with all-wrong labels.
- **Stricter thresholds don't fix it cheaply** (from gen answers, pairs with dissent, cap 40/task): ≥5/9 511 pairs, pair-weighted
  precision .69; ≥6/9 323, .81; ≥7/9 174, .75; ≥8/9 65, .94. Higher precision costs most of the pairs.
- Probe-set agreement can't screen out the consensus trap: tower_of_hanoi PAL agreement on probe 1.0 at 0% accuracy.

## Review response (#106) — H3 headline restated
H3 passes as pre-registered, but it does not depend on the recipe: untrained BASE PAL greedy (51.0; 51.9 after REPL rescore)
already beats the 3B oracle-best-fixed (48.6; ≈49.9 rescored). The H3 result is a **PAL-prompt effect at 1.5B on RG**, not
evidence that training or routing closes a size gap.
