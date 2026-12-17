# bbh-autofmt2: label-free format choice via agreement-routed labels (#85)

Follow-up to `bbh-autofmt` (#84 training: all 4 hypotheses FAILED, D −BASE +0.2, and D *lost* code use on tracking 93%→1%,
penguins −25). Diagnosis (#85, exploratory, `../bbh-autofmt/label_rules_expl.py`):
1. D's pair builder put every unparsed sample in the rejected pool; 39% of forced-PAL samples are unparsed (crashed/no output),
   so rejected outputs were code far more often than chosen ones (e.g. snarks chosen code .17 vs rejected .66) → DPO learned
   "avoid code" everywhere except multistep (the one task where chosen code .57 > rejected .29: code 30→98%, +18).
2. The 14-sample plurality (≥8 votes) almost never fires on tracking 5/7 (coverage .02–.03): code and text answers scatter.
3. A label-free signal does pick the right format: per task, the format whose own samples agree more with each other
   (mean within-format top-answer share) picks code on all 3 tracking tasks, colored, multistep, penguins, counting, date and
   text on disambiguation, movie, snarks, web_of_lies, salient; 15/22 tasks agree with the gold-oracle better format and every large-gap task except
   logical_deduction_three and ruin_names.

Same code as `bbh-autofmt/train.py` (gen 6 AUTO-A + 4 CoT + 4 PAL samples on all 22 train halves, DPO under the AUTO-A
prompt, 880 pairs, 2 epochs, gated2 recipe; eval AUTO-A greedy on held halves), new gen seed 8501, two new pair rules:
- **R (agreement-routed)**: per task pick format by within-format agreement (≥3 parsed answers in that format on ≥20% of
  items); label = that format's plurality (≥3 parsed, share ≥.5); chosen from that format with that answer; rejected = any
  *parsed* sample with a different answer. Offline on #84's samples: 880 pairs, label precision .62, chosen code .57.
- **F (fixed plurality)**: D's rule (≥8 of 14) with rejected restricted to parsed answers. Offline: 876 pairs, prec .74, chosen code .32.
2 seeds each (R1/R2, F1/F2), BASE re-evaluated in the same job.

## Prediction (written before the run)
Metric: macro accuracy over 22 BBH tasks on held halves (125 each, 73/89 for penguins/snarks), AUTO-A greedy, mean of seeds.
Validity: BASE within ±3 of 44.3; unparsed ≤10% and cap hits ≤5% per arm (else that arm is uninterpretable).
- **H1**: R − BASE ≥ +4.0 macro. (P ≈ 35%.)
- **H2**: R − F ≥ +2.0 (routing by agreement beats plurality labels). (P ≈ 40%.)
- **H3**: on T4 = tracking ×3 + colored (tasks where code is better but BASE under-uses it), R code share ≥50% *and*
  R − BASE accuracy ≥ +8. (P ≈ 45%.)
- **H4** (pair-pool fix): F − BASE ≥ +2.2 (= #84's D +0.2 + 2; cross-run reference, different gen seed). (P ≈ 40%.)
Expected: R gains on tracking/colored/multistep, loses some on ruin_names / logical_deduction_three (wrong code picks,
label precision .28/.42); R final log-ratio margin reported (over-optimisation check, danger > ~15).
Interpretation fixed now: H1+H3 pass → a 1.5B model learns *when to call the interpreter* from its own agreement statistics,
no labels; H3 pass but H1 fail → format routing learned but costs elsewhere (check text tasks). H1–H3 fail → format choice
does not distil into one greedy generation at this scale with DPO; stop this line and keep the 10-gen hybrid vote.

Run: Kaggle `train.py 165`. Analysis: `python experiments/bbh-autofmt2/analyze_train.py`.
