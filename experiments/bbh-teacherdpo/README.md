# bbh-teacherdpo: do a stronger small peer's labels beat own-vote labels for the 1.5B's CoT DPO on the BBH gap tasks?

**Why (#112).** bbh-xpanel run 2 (conf., #112): on the 7 BBH language/logic gap tasks Qwen3-1.7B (non-thinking) single samples
score 51.7 vs Qwen2.5-1.5B 33.0 and its own MAJ8 38.2; the cross-family panel gain (+14.2) is mostly this one stronger
member. Label-free DPO on own-vote labels saturates at the own vote (GSM8K, RG, sharpening theory), and RG at matched pair
count found label source mattered little (rg-confound). Here the label quality gap is large (q3-vote label precision ≈ .57 vs
own vote ≈ .37 on held items, exploratory), so this is the cleanest test of whether an *external free label source* moves
the 1.5B's greedy past its own-vote cap when only the labels differ (same own on-policy samples, same pair count, same
recipe). Prior work (2 searches, #110 + #112): ScPO (2411.04109) = own-vote preference pairs; Peer-Predictive Self-Training
(2604.13356) uses small cross-model aggregates for math (+2–4); "LLMs as a Jury" (2607.10139, App. F) compares cross-model
consensus vs own self-consistency as an RL reward target (frontier-size panels). None tests BBH logic/language at 1.5B with
DPO, matched pair counts and seed replication.

## Design
- Items: train half + probe items of the bbh-m5settle split (≈125/task, 7 GAP tasks, ≈875 items) for generation/training;
  eval on the same 839 held items as bbh-rmpilot / bbh-xpanel (never trained on).
- Generation (Kaggle 2×T4, vLLM fp16, CoT prompt `cot_instr`, user turn only, t=0.8, top_p 1, 1024 tokens):
  own = Qwen2.5-1.5B-Instruct k=8 (seed 11211) on GPU0; teacher = Qwen3-1.7B non-thinking k=2 (seed 11212) on GPU1.
- Labels: OWN = plurality of own 8 answers; TCH = plurality of q3's 2 answers (ties → first; unparsed never wins).
- Pairs (identical construction for both arms; only the label differs): chosen = own sample whose parsed answer = label,
  rejected = own sample with a different *parsed* answer; up to 4 pairs/item (dedup texts). **Matched count**: N = min(|OWN|,
  |TCH|, 960); each arm subsampled to N with the training seed.
- Training: the bbh-m5settle recipe (LoRA r16, DPO β 0.1 + NLL α 1.0, lr 5e-5, 2 epochs, eff. batch 16, fp16), CoT prompt,
  max_len 1400. Seeds 11221/11222/11223 per arm (3 seeds × 2 arms).
- Eval: CoT greedy, 1024 tokens, `parse_ans`, BASE + 6 adapters on the 839 held items. Macro = mean of per-task accuracy.
- Time guard: the 3rd seed of both arms is skipped together if the job runs late (then P1 uses 2 seeds, reported).

## Prediction
Written before any output of this job exists. Confirmatory for P1–P3.
- **P1 (primary):** mean-over-seeds TCH greedy macro − mean OWN greedy macro ≥ +3.0. Guess +2.5, P(pass) ≈ 0.4.
- **P2:** mean TCH − BASE greedy ≥ +5.0. Guess +4, P ≈ 0.35.
- **P3 (past the own-vote cap):** mean TCH greedy ≥ 40.2 (= own MAJ8 38.2 on these items, bbh-rmpilot, + 2). P ≈ 0.4.
- Validity: every arm's held unparsed ≤ 10% (else flagged, and its lenient parse reported); final log-ratio margin reported
  (>25 = invalid arm); pairs > 200 per arm.
- Descriptive: per-seed macros, per-task table, OWN − BASE, pooled sign test TCH vs OWN (same seed), label precision of
  pairs (chosen correct), chosen/rejected mean length per arm, cap hits.
- Decision: P1 PASS → external small-peer labels are a working lever past the own-vote cap: next, a teacher-labelled
  chain (M6) or distillation into the 1.5B vs simply switching base to Qwen3-1.7B. P1 FAIL with P2/P3 FAIL → label
  quality is not the bottleneck for CoT DPO at 1.5B on these tasks (consistent with rg-confound); the practical lever is
  the stronger base model itself.

## Results (session #113, confirmatory; Kaggle 181 min, valid)
Time guard skipped OWN3/TCH3, so **2 paired seeds per arm** (not 3). All arms valid: unparsed ≤0.7%, final margin 7.4–9.5,
960 pairs each. Pair label precision (chosen correct): TCH .60/.59 vs OWN .32/.34. Full table: `results.txt`.

| arm | BASE | OWN1 | OWN2 | TCH1 | TCH2 |
|---|---|---|---|---|---|
| held CoT greedy macro (7 gap tasks, 839 items) | 33.7 | 36.2 | 34.9 | 37.3 | 36.4 |

- **P1 FAIL:** mean TCH − mean OWN = +1.3 (bar +3; seeds +1.1, +1.5; pooled sign 248 vs 224, p=.29 descriptive).
- **P2 FAIL:** TCH − BASE = +3.1 (bar +5).
- **P3 FAIL:** TCH 36.8 < 40.2 (own MAJ8 + 2); TCH greedy does not even reach the own MAJ8 (38.2).
- Reading: nearly doubling label precision (.33 → .60) at matched pairs/steps moved greedy only +1.3. Same pattern as
  rg-labelablate/rg-confound: for CoT DPO at 1.5B, label quality is not the bottleneck; label-free (or teacher-labelled)
  preference training on own samples cannot lift these gap tasks past the own vote. The pre-registered branch: the
  practical lever is the stronger base model itself (Qwen3-1.7B single sample 51.7 on these items).
- Per-task swings are large between seeds (disambiguation TCH 52.0 vs 33.6), so ±3 per-task differences are noise.
