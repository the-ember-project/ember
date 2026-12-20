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

## Results (run 2, Kaggle 12-19, 158 GPU min) — confirmatory
Validity: BASE IN unparsed 17.7% (≤20, OK); cap hits BASE 4.9%, G1 1.2%, G2 1.3% (OK). Full table: `results.txt`.
- **H1 PASS.** IN mean +19.9 (G1 +18.8, 205/64 p=2e-18; G2 +21.1, 212/54 p=3e-23). Tracking +35.6/+40.4, non-tracking +10.4/+11.4.
  Almost identical to Qwen2.5-1.5B (IN +21, tracking +41, non-tracking +11).
- **H2 PASS.** OUT mean +2.1 (G1 +1.7, G2 +2.4; both n.s.). wol +4.0/+7.2 (n.s.; Qwen +9.5).
- **H3 PASS.** Precondition met on 4 IN tasks (tracking 5/7, colored, multistep) → mean gain +30.7; failed on counting
  (prec .67) and boolean (prec .68) → −1.6. Gap +32.3 ≥ +5.
- Interpretation (fixed beforehand, narrowed #92 per review): label-free PAL self-training with high-precision own-vote labels
  replicates on Llama-3.2-3B with a similar gain. This is *not* a test of Spurious Rewards (that was about random/wrong rewards;
  here precision is .9–1.0 on tasks that gained), and about half of the IN gain is parseability (see review response).

## Exploratory observations (after seeing results)
- Per task (mean of seeds): tracking5 +42.0, tracking7 +34.0, multistep **+40.8** (46.4 → 83.2/91.2), colored +6.0,
  counting +4.8, boolean **−8.4** (−2.4/−13.6). Multistep unparsed is 0% in all arms, so its gain is accuracy, not format.
- Multistep mechanism (2 items read): BASE decomposes the expression into many hand-assigned variables and mis-transcribes
  the operator structure (e.g. adds two halves that should be subtracted); trained models transcribe the bracketed expression
  directly into Python (`(-4 - 5 + 2 + 7) - (-9 * 6 * -1 - (-3))`). Same pattern as tracking: a minority *delegating* strategy
  (let the interpreter do the work) amplified. Qwen already transcribed directly (multistep BASE ~98%), so this gain is
  Llama-specific headroom, not a different mechanism.
- Label precision, not coverage × precision, sorts the tasks: correct-label share of items (cov×prec) is below greedy for
  multistep (50% vs 54%) and tracking (31%/23% vs 41%/50%), yet those gained most; boolean (62% vs 66%) and counting (59% vs 58%)
  with low-precision labels on most items gained nothing or lost. Consistent with "high-precision subset carrying a reusable
  strategy" > "label information". Two seeds, 6 tasks: descriptive only.

## Review response (2026-12-20, #92; `parsecheck.py` → `parsecheck.txt`, exploratory)
Per-arm unparsed and gain on items BASE parsed:
- IN unparsed BASE 17.7% → G1 9.9%, G2 9.3%. On the 617 BASE-parsed IN items: BASE 61.6 → G1 72.1 (+10.5), G2 73.9 (+12.3).
  Net gain split: ~half (54%/52%) of fixed-minus-broken comes from items BASE left unparsed.
- Tracking: unparsed 31% → 8%/4%; ~70% of its net gain is from BASE-unparsed items; on BASE-parsed items still +15.1/+18.0.
- Non-tracking: unparsed unchanged (11%); +8.8/+10.1 on BASE-parsed items, ~75–80% from wrong→right.
- "Unparsed" here = program crashed, hit the cap or printed nothing mappable, so fixing it is partly working code, not only
  output format. Still, the reasoning-only gain is ≈ **+11** IN, not +20. BASE-parsed subsets are easier (selection), so this
  is a lower-bound-ish view, not exact.
- OUT: unparsed ~41% in all arms, but on BASE-parsed OUT items G is −8 (54.6/55.6 vs 62.9), offset by gains on BASE-unparsed
  items → OUT +2.1 is a reshuffle (training changes which items parse), not a uniform small gain.
- colored_objects is 41% unparsed in all arms; read 3: outputs like "There are 1 orange items remaining." vs number-word
  options — the number→option mapping from bbh-colorfix is evidently not applied in this pipeline. Symmetric across arms, but
  colored's accuracy (and its H3 group membership effect) is understated.
- H3 caveat (review): 4 vs 2 tasks, the 'meets' group dominated by tracking; weak support for the precision rule.
