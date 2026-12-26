# rg-checker-pilot (#103)

Exploratory: pilot — does a self-written checker program give label-free pseudo-labels more precise than own-vote on Reasoning Gym?

## Why
rg-recipe (#103, confirmatory): label-free PAL DPO on own ≥5/9 vote gained +1.8 macro (H1 FAIL) while verifier-labelled DPO
gained +8.7. Pair-weighted label precision was 0.69; stricter vote thresholds trade away most pairs (≥8/9: 65 pairs, .94), and
consensus traps (tower_of_hanoi: 94 pairs, precision 0, probe agreement 1.0) can't be caught by agreement. Many RG tasks are
easier to *check* than to solve (substitute an equation's root, simulate moves, check sortedness). Prior work in this space:
T³RL (2603.02203, tool verification of TTRL rollouts), confidence-conditioned verification TTRL (2606.03608), JURY-RL
(2604.25419, votes propose, proofs dispose), majority-concentration predicts label correctness (2611.09872). New here: a 1.5B
model writing its own checker programs, measured as pair-weighted DPO label precision, on 24 RG tasks.

## Design
Candidates: top-3 distinct PAL answers per item from rg-recipe's train gen (1433 items, 3220 candidates; `cands.json`, no gold).
Qwen2.5-1.5B-Instruct (vLLM fp16, Modal L4) writes a checker per candidate: greedy + 2 samples at t=0.7; verdict = last stdout
line True/False; [m] = majority of the 3. Local analysis (`analyze.py`, gold = task verifier via rg-recipe gen_answers):
checker accept-correct / reject-wrong rates per task; label rules LF5 (own vote ≥5/9, baseline), CV (own-vote label kept only if
checker accepts it, rejected = checker-rejected others), CHK (chosen = most-voted accepted candidate, rejected = rejected ones);
capped pairs (40/task) and pair-weighted precision.

## Expectations and decision rule (written before any output)
- E1: checker[m] reject-wrong ≥ 0.5 and accept-correct ≥ 0.7 overall (guess: 1.5B checkers are weak; P ≈ 0.4).
- E2: some rule (CV or CHK, [g] or [m]) reaches pair-weighted precision ≥ 0.85 with ≥ 300 capped pairs (LF5: .69, 511). P ≈ 0.35.
- E3: on own-vote labels that are wrong, checker[m] rejects ≥ 40%, while rejecting ≤ 15% of right ones.
- Decision: if E2 holds → confirmatory rg-recipe rerun with that rule vs LF5 vs VER on the same eval items (fresh training seeds).
  If E2 fails but E3 holds on some tasks → per-task analysis only, no training. If both fail → self-checking at 1.5B is not a
  usable label source on RG; consider the 3B as checker (cross-model) as the next pilot.

## Results (#104, exploratory; `analyze.py` → results.txt, `taskgate_expl.py` post hoc)
- **E1 FAIL**: checker[m] accept-correct 0.62 (bar .7), reject-wrong 0.58 (bar .5); 21% of candidates get no verdict. Checkers
  are good on arithmetic-like tasks (gcd, count_primes, basic_arithmetic, simple_equations: ≥.9/.7) and useless on search /
  simulation tasks (maze, tower_of_hanoi, dice, zebra, shortest_path: accept-correct ≤.07).
- **E2 FAIL**: best rule CV[g] precision .861 but only 180 capped pairs (bar 300); CV[m] .822/208; CHK[g] .613/431; CHK[m]
  .623/492; LF5 baseline .691/511. Accepting minority answers (CHK) adds coverage but lowers precision.
- **E3 FAIL (narrowly)**: checker[m] rejects 36% of 103 wrong own-vote labels (bar 40%) and 12% of 617 right ones (bar ≤15%).
- Post hoc task gate (keep a task if the checker accepts ≥X of its own-vote labels): best ≥.6 → 222 pairs at .849; rej ≤.3 →
  302 at .832. Not enough. The consensus trap rotate_matrix passes the gate (checker accepts 54% of its all-wrong labels).
- Decision (pre-written): both fail → self-checking at 1.5B is not a usable label source on RG. Before trying a 3B checker, I
  queued an oracle ablation (rg-labelablate) to learn whether a perfect filter would even close the LF→VER gap.
