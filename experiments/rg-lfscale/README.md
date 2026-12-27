# rg-lfscale (#107): does label-free PAL DPO gain grow with more unlabelled items?

Motivation: rg-confound (#107, conf.) found that at a matched 372 pairs, verifier-labelled pairs are no better than
gold-filtered own-vote pairs (C1 +0.4) or than plain own-vote pairs (+1.7), while VER at 644 pairs beats VER at 372 by +4.8.
So the verifier's edge on RG looked like *quantity* of usable pairs, not per-pair quality. Exploratory hypothesis: label-free
(own-vote, MINV 5/9) DPO is limited by how many items it sees, not by its own majority — so 3× more unlabelled items should help.
Prior work: sharpening theory (Huang et al.) predicts label-free self-training is capped by what the model's majority already
knows; TTRL/ScPO scale with unlabelled data. This tests which wins at 1.5B, PAL format, RG.

Design (Kaggle 2×T4, Qwen2.5-1.5B-Instruct, code = rg-confound run.py with minimal changes):
- Train items: RG seed 6101, **180 per task** (first 60 = rg-recipe's items; checked superset, no eval overlap). Gen: PAL greedy +
  8 samples T=0.8, seed 10101, split into 2 parts over 2 GPUs.
- Pairs: LF own-vote (≥5/9), per-task cap 120 and total cap 2880 (both 3× rg-recipe's 40/960). Estimate from the 60-item
  answers: ~1500 LF pairs at precision ~0.69.
- **Matched optimiser steps:** 1 epoch, grad-accum = ceil(pairs / 64) so ≈64 steps (LF1/LF2 had 64 steps at 2 epochs × ~505
  pairs, accum 16). Same lr 5e-5, beta 0.1, NLL alpha 1, LoRA r16.
- Arms: LFbigA (train seed 10711), LFbigB (10712). Exploratory if time: VERbig (verifier pairs, same settings, seed 10713).
- Eval: PAL greedy on the same 1200 RG eval items (QHASH 7735cf22f6), strict in-job scorer. Old arms (BASE, LF1, LF2, VER,
  VER2) read from rg-recipe / rg-labelablate outputs. `python analyze.py > results.txt`.

## Prediction
Metric: macro PAL-greedy accuracy over 24 RG tasks (analyze.py). Old means: LF (LF1, LF2) 52.85; VER (VER, VER2) 58.65.
- **S1 (label-free scales with unlabelled data):** mean(LFbigA, LFbigB) − mean(LF1, LF2) ≥ +3.0 AND each LFbig seed above the
  LF mean. Guess: +2.5 (P ≈ 0.45).
- **S2 (closes most of the verifier gap):** mean(LFbig) ≥ mean(VER, VER2) − 2 (≥ 56.65). Guess: FAIL (P ≈ 0.25).
- Validity: train QHASH identical for both gen parts; each LFbig arm ≥ 1200 pairs; final log-ratio margin < 25; eval QHASH
  7735cf22f6; all phases rc=0. Report unparsed % for every arm. Seed spread here is ~4 pts (LF1 50.9 vs LF2 54.8).
- Descriptive/exploratory: VERbig − VER mean; per-task change on consensus-trap tasks (rotate_matrix, tower_of_hanoi) where
  own-vote labels are wrong — more LF data should *not* help there.
- Decision: S1 PASS → label-free gain is data-limited, not majority-capped at this scale; next test the same on a domain with
  no verifier (BBH via more unlabelled items) and a 9× point. S1 FAIL → own-vote labels saturate regardless of data; the count
  effect is verifier-only; close the RG label-free line.
Confirmatory for S1–S2. Caveats: LFbig differs from LF in epochs (1 vs 2) and batch (accum ~25 vs 16) as well as data;
eval items reused from earlier RG runs (old arms already seen on them, new arms are fresh training runs).

Tests (#107): dryrun_flow FAKE=1 NGPU=2 (7 smoke + 7 main phases, rc 0); FAKE gen of both parts (72 unique items);
build_pairs on rg-confound's real 60-item answers (LF 747 uncapped / 517 at cap 40; VER 1134 / 648); analyze.py on fake copies.
