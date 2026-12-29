# bbh-rmpilot: can a free 1.7B reward model beat the 1.5B's own vote on the BBH tasks where it trails 3B?

**Why (#109).** bbh-m5settle met M5-BBH only marginally (−1.8 vs 3B). The residual gap sits in 7 language/logic tasks
(date, temporal_sequences, logical_deduction 5/7, disambiguation, salient_translation, snarks) where Qwen2.5-1.5B's own
vote is far below 3B CoT greedy, and label-free self-training saturates at the own vote (GSM8K, RG lfscale/confound). So
the next lever must be external. On MATH, Skywork-Reward-V2-Qwen3-1.7B weighting of 8 samples gave +5.0 over SC8
(math-verify, AUROC .90). Does that general ORM also see errors in non-math logic/language reasoning? If yes, it is an
external label source for training (pairs beyond the own vote) and an inference selector. Prior work found (2 searches):
RM/GenSelect best-of-N work targets math/code (2602.02143 GenSelect at 1.7B; Skywork-Reward-V2 2507.01352 reports RM
benchmarks, not BBH best-of-N); I found no measurement of a small general ORM selecting small-model CoT on BBH logic tasks.

## Design
- Items: held halves (bbh-m5settle split, Random(1234), second half) of the 7 GAP tasks, 839 items. S3G (3B CoT greedy,
  bbh-router-3b) exists for the same uids (descriptive comparison only).
- Policy: Qwen2.5-1.5B-Instruct, CoT prompt and parser of bbh-hybrid/m5settle (`cot_instr`, `parse_ans`), k=8 samples,
  t=0.8, 1024 tokens, fresh seed 10911 (vLLM, Kaggle T4).
- RM: Skywork-Reward-V2-Qwen3-1.7B (primary, fp16, NaN → fp32 re-score), 0.6B (exploratory), input = [user: question +
  CoT instruction, assistant: full response].
- Selectors over the same 8 samples: MAJ8 = plurality of parsed answers (ties → earliest sample); **WSC8** = plurality
  weighted by sigmoid(score) (ties → earliest); BoN8 = answer of the top-scoring parsed sample; ORACLE8 = any sample right.
  Unparsed samples never win. Macro = mean of per-task accuracy over the 7 tasks.
- Analysis: `analyze.py` → `results.txt`.

## Prediction
Written before any output of this job exists. Confirmatory for P1–P3.
- **P1 (primary):** WSC8 − MAJ8 ≥ +3.0 macro (7 GAP tasks, rm17). Guess +1.5, P(pass) ≈ 0.35 (math-like gain expected only on
  date/temporal; snarks/disambiguation/salient are judgement tasks where a preference RM may echo the policy's own bias).
- **P2:** pooled within-item AUROC of rm17 score vs correctness (items with ≥1 right and ≥1 wrong parsed sample) ≥ 0.65.
  Guess 0.66, P ≈ 0.5.
- **P3 (headroom):** ORACLE8 − MAJ8 ≥ 15 macro. Guess +30, P ≈ 0.9.
- Validity: ≥90% of samples parsed; 0 non-finite final scores; all phases rc=0. Else report invalid.
- Descriptive: pooled paired sign test WSC8 vs MAJ8; per-task table; BoN8; rm06; WSC8 − S3G.
- Decision: P1 PASS → build RM-labelled DPO pairs (chosen = top-RM answer, which can differ from the own vote) on these tasks
  and test whether *greedy* gains beyond own-vote training (external label source; M3/M6 lever). P1 FAIL & P2 < .6 → a
  general ORM cannot see these errors at this size; drop ORMs for BBH and try a stronger free judge or task tools.

## Results (#110, Kaggle 37 min, all phases rc 0; confirmatory)
Valid: 839 items, 6712 samples, 0.3% unparsed, 0 non-finite scores. Full table: `results.txt`.
| macro (7 GAP tasks) | S1 | MAJ8 | WSC8 | BoN8 | ORACLE8 | 3B greedy |
|---|---|---|---|---|---|---|
| rm17 | 32.9 | 38.2 | 41.1 | 42.8 | 80.4 | 54.3 |
| rm06 (expl.) | 32.9 | 38.2 | 40.2 | 38.9 | 80.4 | 54.3 |
- **P1 FAIL:** WSC8 − MAJ8 = +2.9 (bar +3.0). Pooled sign test 42 fixed / 17 broken, p=.0016 (descriptive): a real but small gain.
- **P2 FAIL:** within-item AUROC .612 (bar .65; item-mean .596).
- **P3 PASS:** ORACLE8 − MAJ8 = +42.2 (inflated by chance on 3–7-option MC).
- Descriptive: BoN8 +4.6 over MAJ8 (logical_deduction 5/7 +12/+11, temporal +19; disambiguation −14). WSC8 still −13.3 vs 3B.
- Decision: neither pre-registered branch fits exactly (P1 just short, AUROC between .6 and .65). The RM's top answer is
  right on only ~41–43% of items, so RM-labelled DPO would train mostly on wrong labels (below the ≥.8 precision regime, and
  rg-confound showed per-pair label source barely matters at 1.5B). **RM-labelled training on BBH not pursued.** A general ORM
  is a weak selector on BBH logic/language (AUROC .61 vs .90 on MATH). Next external lever: cross-family small-model panel
  (bbh-xpanel).
