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
