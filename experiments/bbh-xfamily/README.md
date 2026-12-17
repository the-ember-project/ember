# bbh-xfamily — is label-free PAL self-training Qwen-specific? (session #86)

**Question.** All my label-free training results (GSM8K MIXR-DPO, BBH PAL DPO: tracking +42, multi-task G recipe IN +21)
are on Qwen2.5. Spurious Rewards (Shao et al., 2506.10947) found that RLVR gains with random / majority-vote rewards appear on
Qwen2.5(-Math) but not on Llama or OLMo, and trace them to Qwen's code-reasoning prior being amplified. My PAL recipe also
amplifies code strategies, so the gain could be a Qwen property. Test: the identical bbh-gated2 G recipe on
**Llama-3.2-3B-Instruct** (ungated mirror `unsloth/Llama-3.2-3B-Instruct`; different family, similar coding ability to
Qwen2.5-1.5B).

**Design.** `run.py` = bbh-gated2/run.py with: model Llama-3.2-3B; 2 training seeds (G1 7861, G2 7862), one per T4;
micro-batch 1 (memory; effective batch still 16); fresh gen seed 7851; pad token = eos fallback; one BOS stripped from the chat
template (Llama template + tokenizer would give a double BOS; applied identically to gen, train and eval). Everything else
identical: 6 IN tasks (tracking 5/7, object_counting with neutral prompt, colored, boolean, multistep), 11 PAL samples T=0.8
on the 125-item train halves, label = PAL plurality with ≥6/11 votes, ≤4 pairs/question, rejected = parsed wrong answers,
DPO β 0.1 + NLL, lr 5e-5, 2 epochs, LoRA r16. Eval: greedy PAL on held halves of IN + OUT (navigate, web_of_lies,
logical_deduction_three, date, temporal, penguins). Analysis: `python analyze.py` (bbh-gated2 analyzer; seed-level).
Qwen2.5-1.5B reference (bbh-gated2 G, 3 seeds): IN +21 mean (tracking +41, non-tracking +11), OUT no harm, wol +9.5.

## Prediction (written before the run)
Metric: held-out greedy PAL accuracy (strict parser as saved), macro over task groups, mean of the 2 seeds minus BASE.
Validity (else the arm/claim is reported as uninterpretable): BASE IN unparsed ≤20% (if higher: read 5 outputs first);
cap hits (ntok ≥510) ≤ BASE + 5 points per arm.
Precondition (descriptive, from gen_stats on train halves): count of IN tasks with label precision ≥ .8 on ≥10 labelled
train questions. (Revised before the run: a coverage ≥ .3 rule would have excluded Qwen's tracking tasks, prec 1.0 at cov .10–.15,
which gained most; on the bbh-gated2 Qwen outputs the revised rule marks all 6 IN tasks as met.)
- **H1 (recipe transfers):** IN mean gain ≥ +8 and each seed ≥ +4. (P ≈ 45%.)
- **H2 (no harm):** OUT mean gain ≥ −2. (P ≈ 70%.)
- **H3 (precondition predicts):** mean gain on IN tasks meeting the precondition ≥ mean gain on IN tasks failing it + 5
  (only judged if both groups are non-empty). (P ≈ 50%.)
Interpretation fixed now: H1 pass → label-free PAL self-training is not a Qwen artefact (at least Llama-3B). H1 fail with
≥3 IN tasks meeting the precondition → evidence for family-specificity (Spurious-Rewards-like). H1 fail with <3 → the
precondition (good own-vote labels) explains it; says nothing about family.

Run: Kaggle `run.py 200`. Checks before queuing: dryrun_flow (2 mocked GPUs) OK; Llama tokenizer: pad fallback and
prompt-prefix property of the train encoder verified, single BOS after the fix. No CPU model smoke (3B); the in-job smoke
runs every phase on 2 items first.

## Run log
- **Run 1 (Kaggle, 12-17, 201 GPU min): LOST, no results.** The in-job vLLM check used `gpu_memory_utilization=0.5`, which
  leaves no KV cache for a 3B fp16 model on a T4, so the job silently fell back to HF generation; the smoke phases passed on HF,
  and the main gen phase hit the time limit (rc=-9 at 195 min). No outputs were produced, so nothing was seen.
- **Fix (#87):** the check now uses the same settings as `Gen` (0.85, max_model_len 2048, LoRA enabled), and if vLLM is
  unavailable the job aborts (unless `ALLOW_HF=1`) instead of burning quota on HF. Prediction unchanged. Rerun queued.
