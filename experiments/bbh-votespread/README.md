# bbh-votespread: how much does a BASE PAL vote move between sample draws? (CPU only, saved samples)

Motivation: weekly review 2026-12-13 — navigate's held-out vote was 64.0 in bbh-bimodal (maj@8) and 74.4 in bbh-votepred (maj@12),
and I used ±5 windows around single VOTE draws (votepred H1). This measures the sampling spread of a vote, so later "trained vs own
vote" comparisons and label-quality gates can use a stated noise level instead of a guess. No GPU; uses saved samples only.

## Data
- bbh-bimodal `gen_<task>.jsonl.gz`: 12 tasks × 250 items, `pal[0]` = greedy, `pal[1:9]` = 8 samples at T=0.8 (Qwen2.5-1.5B-Instruct, P0 prompts).
- bbh-votepred `eval_VOTE.jsonl`: held half (125 items) of boolean, multistep, navigate, 12 samples at T=0.8, same prompts/parser.
- Pool for those 3 tasks on held items: 8 + 12 = 20 samples/item. All other tasks: 8 samples/item. Everything on the 125 held items.

## Method
Bootstrap (2000 reps, seed 20261218): per item draw k samples with replacement from its pool, majority over parsed answers,
ties broken uniformly at random, no parsed answer = wrong; accuracy over 125 items. sd of that accuracy = vote spread at k.
Validity check (pooling the two runs): per-sample accuracy of bimodal vs votepred samples on the same held items differs by ≤5 pts
per task (otherwise the runs aren't the same distribution and P3 is reported as invalid).

## Prediction (written before computing anything)
- **P1:** navigate held maj@8 sd (20-sample pool) ≥ 3.0 pts. Predicted PASS (~4).
- **P2:** median over the 12 bimodal tasks of held maj@8 sd (8-sample pool) ≥ 2.0 pts. Predicted PASS (~2.5).
- **P3:** navigate's observed gap (bimodal maj@8 − votepred maj@12 = 64.0 − 74.4 = −10.4) lies inside the central 95% of the
  bootstrap distribution of (maj@8 − maj@12), both drawn independently from the 20-sample pool. Predicted PASS (borderline).
- Reported without criterion: sd at k = 4, 8, 12, 20 for the 3 pooled tasks; sd at k = 4, 8 for all 12 tasks; implication for
  ±5 windows (sd of trained − vote with seed sd 3–5).
Caveat known in advance: with-replacement bootstrap from a finite pool understates spread as k approaches the pool size.

## Results (confirmatory for P1–P3; run 2026-12-18, `python spread.py` → `results.txt`, ~1 min CPU)
**Data finding first:** bbh-votepred's held half is bbh-bimodal's *train* half (the two runs split the 250 items differently;
0 of 125 held uids overlap). So the "64.0 vs 74.4" navigate gap quoted in votepred's README and in the 12-13 review compared
**different items**, not two draws on the same items. The pooled analysis below uses votepred's held items (20 samples/item there).

- **P1 FAIL:** navigate maj@8 bootstrap sd = 2.65 (needed ≥3.0). Validity OK: per-sample accuracy bimodal 54.6 vs votepred 55.6.
- **P2 PASS:** median held maj@8 sd over 12 tasks = 2.69 (range 2.15 multistep – 3.52 web_of_lies).
- **P3 NOT TESTABLE as written (relabelled #92; the re-based check below is exploratory):** on identical items navigate maj@8 (bimodal) 72.0 vs maj@12 (votepred) 74.4,
  gap −2.4, inside the bootstrap 95% [−8.0, +6.4]. The literal −10.4 of the prediction is a different-item comparison and
  can't be tested against a same-item noise distribution; what it reflects is a split difference (navigate's two halves differ
  by ~5–8 vote points), not vote instability.
- Same items, other tasks: boolean 82.4 vs 80.8, multistep 98.4 vs 98.4 — two independent vote draws agree within 2.4 pts on all 3.
- sd by k (pooled tasks, with replacement): navigate 3.15/2.65/2.50/2.16 at k=4/8/12/20; boolean 3.13/2.70/2.58/2.23; multistep
  2.69/1.58/1.11/0.82. Without replacement (8 of 20): 2.36 / 2.50 / 0.97.

**Caveats.** With-replacement bootstrap at k = pool size behaves like a smaller vote (fewer distinct samples) and is biased low in
level, strongly when parsed samples are sparse (date: original-rule maj@8 45.6 vs bootstrap mean 35.7), so the sd figures are
approximate (±~0.5). n=125 per task, one model (Qwen2.5-1.5B), PAL format.

**What it means.** A single maj@8–12 vote draw on 125 items has sd ≈ 2.5–3 pts. Comparing a 2-seed trained mean (seed sd 3–5)
to one vote draw: sd(diff) ≈ 3.5–4.4, so a ±5 window is only ±1.1–1.4 sd (~75–85% coverage under the null) — too tight, as the
review said, but for seed noise more than vote noise. Navigate's +10.4 over its train-half vote (69.6) in votepred is ≈2.4–3 sd
and stays a real counterexample to "trained ≈ own vote"; the "vote flipped on sampling noise" part of the review is not supported.

## Review response (2026-12-20, #92)
Accepted: P3 as written (the −10.4 gap) was not testable because the two runs used different items; the same-item
re-basing (−2.4) was chosen after seeing the data, so **P3 = not testable as written; the same-item check is exploratory.**
The split-mismatch finding stands.
