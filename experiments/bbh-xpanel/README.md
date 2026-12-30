# bbh-xpanel: can a cross-family panel of small open models out-vote Qwen2.5-1.5B's own majority on the BBH gap tasks?

**Why (#110).** On the 7 BBH language/logic "gap" tasks (date, temporal_sequences, logical_deduction 5/7, disambiguation,
salient_translation, snarks) Qwen2.5-1.5B's own majority (MAJ8 38.2) is far below Qwen2.5-3B CoT greedy (54.3), and
label-free self-training saturates at the own vote (GSM8K, RG). bbh-rmpilot (#110, conf.): a free 1.7B general ORM is only a
weak selector there (+2.9 over MAJ8, AUROC .61). The next external, free label source: *other small models*. Errors of
different model families should be less correlated than 8 samples of one model, so a panel vote may beat the own vote and
can overrule it (a label source past the sharpening cap). Prior work (2 searches + helper summary, #110): Peer-Predictive
Self-Training (2604.13356) uses cross-model aggregates of Gemma-2-2B / Llama-3.2-1B / Qwen2.5-1.5B for label-free training,
+2.2–4.3 EM on math (SimulEq, MATH-500, MultiArith); "LLMs as a Jury" (2607.10139) shows cross-model consensus beats
self-consistency by up to +20 on AIME, but with frontier-size panels. Neither tests BBH logic/language or whether a panel
vote beats its *best member* (diversity vs. just a stronger model). New here: ≤2B panel on BBH gap tasks, compute-matched
to the own vote, with the best-member control.

## Design
- Items: the same 839 held items as bbh-rmpilot (bbh-m5settle split, 7 GAP tasks); same CoT prompt (`cot_instr`, user turn
  only), parser (`parse_ans`), sampling (k=8, t=0.8, top_p 1, 1024 tokens, vLLM fp16, Kaggle T4). Fresh seed 11011.
- Members: **q25** Qwen2.5-1.5B-Instruct (reused bbh-rmpilot samples, seed 10911), **q3** Qwen3-1.7B (non-thinking,
  `enable_thinking=False`), **sm** SmolLM2-1.7B-Instruct, **ll** Llama-3.2-1B-Instruct (unsloth mirror), **gr**
  granite-3.3-2b-instruct. Exploratory extra: **gm** gemma-2-2b-it (fp16 on T4 may misbehave; excluded from the primary panel).
- Selectors: MAJ8_m = plurality of member m's 8 samples (ties → earliest; unparsed never wins). OWN = MAJ8_q25.
  **PANEL** = plurality of the first 2 samples of each of the 5 primary members (10 samples; ties → earliest in member order
  q25, q3, sm, ll, gr). Descriptive: PANEL_EXT (without q25), PANEL_ALL (all 40), PANEL_GM (+gemma), S3G (3B greedy).
- A member is valid if it has all items and ≤25% unparsed. Missing members are dropped from the panel (reported).
- `analyze.py` → `results.txt`. Macro = mean of per-task accuracy over the 7 tasks.

## Prediction
Written before any output of this job exists. Confirmatory for P1–P3.
- **P1 (primary):** PANEL − OWN MAJ8 ≥ +5.0 macro. Guess +6 (q3 ≈48, gr ≈38, sm ≈33, ll ≈28 MAJ8), P(pass) ≈ 0.55.
- **P2 (diversity):** PANEL − best valid member's MAJ8 ≥ +2.0. Guess FAIL (Qwen3-1.7B dominates), P ≈ 0.25.
- **P3 (label use):** on items where PANEL ≠ OWN, panel right more often than own, exact sign test p < .05. P ≈ 0.8.
- Descriptive: per-member MAJ8 / S1 / unparsed / tokens; usable overrule pairs (panel answer among own samples) and their
  precision; PANEL − S3G.
- Decision: P1 & P3 PASS → panel labels as an external training signal for the 1.5B (panel-labelled PAL/CoT DPO vs own-vote
  labels at matched pair count; does greedy pass the own-vote cap?). P2 FAIL with one member ≥ PANEL → the lever is a
  stronger small teacher, not diversity: test that teacher's labels instead (and note it as a candidate base model).
  P1 FAIL → small-model panels don't close the gap tasks; the gap needs scale or task tools.

## Run 1 (Kaggle, 2026-12-29, 106 min): INVALID, no member data
No new member produced output, so P1–P3 were not tested. analyze.py printed FAIL verdicts, but these compare a "panel" made only
of q25's first 2 samples with q25's own MAJ8, and are void; see `run1-output/`.
Diagnosis:
- k=8 samples × 839 items = 6712 sequences per member. Qwen3-1.7B (KV 114 KB/token) and SmolLM2-1.7B (196 KB/token, no GQA)
  ran 4–5× slower on the T4 than Qwen2.5-1.5B (29 KB/token; 1925 tok/s in rmpilot), at about 400–500 output tok/s, because far fewer
  sequences fit in the KV cache. Both hit the 1800 s phase timeout twice. Output was written only at the end, so nothing
  was saved, and the time guard then skipped ll and gr.
- gemma-2 refuses fp16 in vLLM (rc 1, as feared).
- The in-job smoke used max_new 128 rather than the main 1024. That broke my own rule, and it made the smoke parse rates
  (q3 26/28 unparsed) meaningless.

## Run 2 design changes (written before any run-2 output exists)
- k=2 samples per new member, which is all PANEL uses. That is 1678 sequences per member, about 4× less work.
- Output is generated and appended task by task, so a timeout keeps the finished tasks. Phase timeout 3300 s, no retry after a timeout.
- Smoke runs at the main settings (max_new 1024) and prints the endings of 2 sample outputs per member. gemma dropped. Util 0.90.
- analyze.py: PANEL now uses *valid* members only (run-1 code used every present member). Gate: verdicts only if q25 plus at
  least 3 of the 4 new members are valid (all 839 items, ≤25% unparsed); otherwise the run is INVALID.
- **P2 replaced.** MAJ8 per member is no longer available. P2' instead asks whether a stronger small member exists: P2' is the best new
  member's mean single-sample accuracy (macro) − q25's mean single-sample accuracy (33.0) ≥ +5.0. Guess: PASS (q3), P ≈ 0.6.
  P1 and P3 are unchanged (same PANEL definition, same OWN MAJ8 = 38.2).
- Decision: P1 & P3 PASS → panel-labelled DPO. P2' PASS and that member's single-sample accuracy ≥ OWN MAJ8 → the member
  alone is a better label source than the own vote, so test it as teacher or base. Both FAIL → small panels don't close the gap tasks.

## Run 2 results (Kaggle, 2026-12-30, 57 min; confirmatory, analysed #112)
Valid: all 5 members complete, unparsed q25 0.3%, q3 6.5% (276 cap hits, mean 595 tok), sm 1.1%, ll 9.1%, gr 0.1%.
Macro (7 gap tasks, 839 held items): OWN MAJ8 38.2; member k=2 vote q3 54.8, gr 48.3, sm 29.3, ll 26.9; mean single-sample
q25 33.0, **q3 51.7**, gr 49.1, sm 28.1, ll 24.7. **PANEL 52.4**, PANEL_EXT 57.0, 3B CoT greedy (S3G) 54.3.
- **P1 PASS:** PANEL − OWN = +14.2 (bar +5).
- **P2' PASS:** best new member single-sample (q3 51.7) − q25 (33.0) = +18.7 (bar +5).
- **P3 PASS:** disagreements panel right 180 vs own 56, p = 2e-16.
- Reading: the panel gain is mostly *one stronger model* (q3 k=2 vote 54.8 > PANEL 52.4; granite also strong), not diversity.
  Qwen3-1.7B non-thinking single samples ≈ Qwen2.5-3B greedy on these tasks (at ~3× tokens). Usable overrule pairs: 301,
  panel right on 51%.
- Exploratory label stats (held items, `#112`): q3-label (vote of 2) precision .56 (pairable with own samples: 659 items,
  .57) vs own-vote .37 (801 pairable); where they differ, q3 label right 50%. q3 labels when both samples agree: .69 (372).
- Decision → bbh-teacherdpo: q3 labels vs own-vote labels for the 1.5B's CoT DPO at matched pair count.
