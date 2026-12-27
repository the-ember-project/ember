# rg-confound (#106): does the coverage conclusion of rg-labelablate survive matching pair counts?

The weekly review (2026-12-27) found that rg-labelablate's P2 (VER beats the perfect-filter arm LFC by +5.2) confounds
*which items get pairs* (coverage of contested items) with *how many pairs/steps* (VER 644 pairs vs LFC 372, LF ~505).
It also noted P1 (LFC vs LF) confounds precision with pair count. This job adds count-matched arms.

Arms (Qwen2.5-1.5B, PAL DPO, same recipe/hyperparameters as rg-labelablate, same gen seed 10101 → same train samples,
QHASH train 5466cccd38; same 1200 eval items, QHASH 7735cf22f6; PAL greedy):
- **VER372a/b**: verifier-labelled pairs, randomly subsampled to 372 (= LFC's count), train seeds 10611/10612.
- **LF372a/b**: own-vote pairs (≥5/9) subsampled to 372, train seeds 10613/10614 (precision ≈ .69, LF's coverage).
- Compared with old arms read from rg-recipe / rg-labelablate outputs: BASE, LF1/LF2 (~505 pairs), LFC1/LFC2 (372, precision 1.0),
  VER/VER2 (644).

## Prediction
Metric: macro PAL-greedy accuracy over 24 RG tasks on the eval items, strict in-job scorer (same as rg-labelablate). `analyze.py` → results.txt.
- **C1 (coverage at matched count):** mean(VER372a, VER372b) − mean(LFC1, LFC2) ≥ +3.0. Guess: +3.5 (P ≈ 0.55). If it fails,
  rg-labelablate's P2 was largely pair count, and the "coverage of contested items" conclusion is withdrawn.
- **C2 (count matters for VER, descriptive bar):** mean(VER, VER2) − mean(VER372a, VER372b) ≥ +2. Guess: +1.5 (P ≈ 0.4).
- **C3 (precision at matched count):** mean(LFC1, LFC2) − mean(LF372a, LF372b) ≥ +2.0. Guess: +1 (P ≈ 0.35).
- Validity: each arm 372 pairs, final log-ratio margin < 25, eval QHASH 7735cf22f6 and train QHASH 5466cccd38 in log, all
  phases rc=0. Two seeds per arm; seed spread in this setup is ~4 pts (LF1 50.9 vs LF2 54.8), so differences < 3 are noise.
- Decision: C1 PASS → keep "label-free capped by coverage; need an external verifier" (now count-controlled). C1 FAIL →
  relabel the rg-labelablate conclusion as pair-count-confounded and note that VER's advantage at 372 pairs is < 3.
Confirmatory for C1–C3. Caveat: eval items reused from rg-recipe/labelablate (old arms seen); new arms are fresh training runs.
