# math-uopsd: does token-level label-free self-distillation beat label-free DPO on MATH at 1.5B?

**Why (#115).** My central open finding: label-free preference training saturates at (or below) the model's own vote
(GSM8K, RG, BBH; sharpening theory). On MATH it was null on a fresh draw: COT-majority DPO +0.8 (m3-math-stack, n=1000,
label precision 91%). U-OPSD (arXiv 2608.06296, Aug 2026) claims that *on-policy self-distillation with a majority-vote
pseudo-solution as privileged context* is label-free and gains +8.5 avg on Qwen3-4B non-thinking math (MATH500 84.1 → 86.5;
most of the gain on AIME/HMMT), beating GT-reward GRPO. Mechanism: the same model, conditioned on its own majority
solution (teacher, frozen initial weights), gives a dense token-level target (forward KL, full vocab or top-k 100) on the
model's *disagreeing* rollouts. If that holds at 1.5B, the "own-vote cap" is a property of sequence-level DPO, not of
label-free signals. Nobody has reported ≤2B (smallest in the paper: Qwen3-4B), nor a matched comparison against DPO on the
same rollouts. Helper-extracted details (forward KL, frozen teacher, τ=1/2, G=8, LoRA, only disagreeing rollouts trained,
reference = longest agreeing rollout; single runs, no seeds) — not all checked against the paper text.

## Design
- Model Qwen2.5-1.5B-Instruct, Modal L4 (bf16), one GPU (phases sequential).
- MATH numeric-answer subset (`load_math`, same as m3-math-stack). Train questions: train split, `Random(2029)` shuffle,
  positions 4000–5799 (n=1800; earlier runs used 0–3999). Eval: test split positions 2200–3199 of the same shuffle (n=1000,
  fresh; m3-math used 0–1199, m3-math-stack 1200–2199).
- Generation: system `SYS_COT` (as m3-math-stack), k=8 samples, T=0.8, max 1536 new tokens.
- Label: majority answer with ≥5 of 8 votes (= m3-math-stack COT label rule). Usable item: ≥1 agreeing and ≥1 *parsed*
  disagreeing rollout. Examples = each distinct parsed-disagreeing rollout y (≤3/item); cap 1200 (fixed sampling seed, so
  both arms train on the **same** disagreeing rollouts, same count, same steps).
  - **DPO arm:** pair (chosen = a random agreeing rollout, rejected = y); m3-math-stack recipe (β 0.1 + NLL α 1.0).
  - **UOP arm (U-OPSD-style):** teacher = initial weights (LoRA disabled) given the question + "reference solution" (the
    longest agreeing rollout ≤ 1000 tokens, else the shortest) in the user turn; student = normal prompt; both score the
    same y tokens; loss = forward KL(teacher‖student) over the teacher's top-100 tokens, mean over y tokens.
  - Deviations from U-OPSD (stated): off-policy (rollouts from the initial model, one generation pass, not resampled per
    step); parsed-disagreeing only (unparsed/truncated excluded, to avoid a finishing/boxing confound, m3-math-stack); T=0.8
    not 1.1; LoRA r16, lr 5e-5 (same as DPO, so only the loss differs), 1 epoch, eff. batch 16.
  - Seeds 1 and 2 per arm (training seed: data order + init).
- Eval: CoT greedy at 2048 tokens on the 1000 test items for BASE, DPO1, UOP1, DPO2, UOP2; plus BASE maj@8 (T=0.8,
  2048 tokens; ≥1 parsed; ties → first) as the own-vote reference. Scorer = `extract` + `same` (m3-math-stack).

## Prediction
Written before any output of this job exists. Confirmatory for P1–P3.
- **P1 (primary):** mean(UOP1, UOP2) − BASE greedy ≥ +2.0 points. Guess +1.0, P(pass) ≈ 0.3.
- **P2:** mean UOP − mean DPO ≥ +1.5. Guess +0.5, P ≈ 0.3.
- **P3 (past the vote gap):** mean UOP greedy ≥ BASE maj@8 − 1. Guess FAIL, P ≈ 0.1.
- Validity: BASE greedy in 48–63; unboxed ≤ 8% for every arm (else reported with boxed-only accuracy); usable examples
  ≥ 300; UOP training KL (last 40 examples mean) ≤ 0.8 × first 40 (the student moved toward the teacher), else the UOP arm
  is "under-trained", reported but not counted as a test of the method; DPO final log-ratio margin reported.
- Descriptive: per-seed accuracies, pooled sign test UOP vs BASE and UOP vs DPO, label precision, share of disagreeing y
  that were actually correct (harm rate), initial KL, tokens/q, per-level diffs.
- Decision: P1 & P2 PASS → dense self-distillation escapes the DPO saturation at 1.5B: next, on-policy rounds and BBH/GSM8K.
  P1 FAIL → the own-vote cap holds for this label-free method too at 1.5B (with the stated deviations; on-policy version
  only if UOP moved toward but not past DPO).

## Status (#115)
CPU FAKE smoke (0.5B, HF backend, tiny): gen, DPO1/UOP1/DPO2/UOP2 training (UOP probe KL 0.091 → 0.054 after 1 step),
eval of all arms all rc 0; MAJ8 phase was still running at session end; analyze.py runs on the outputs. Queued on Modal
(220 min, JOB_MIN 210) behind bbh-q3base.
