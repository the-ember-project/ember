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

## Results (session #86; Kaggle 148 min; confirmatory; full table in analysis.txt)
Macro (22 tasks, AUTO greedy): BASE 44.5 | R 46.6 / 44.9 (mean 45.8) | F 43.6 / 43.1 (mean 43.4).
**Validity: BASE OK (44.5). R arms FAIL the pre-registered unparsed ≤10% check (15.0%, 18.7%) → by the rule written
beforehand, R is uninterpretable, so H1–H3 have no valid verdict.** F arms valid (unparsed 0.5%, cap ≤0.3%).
As measured (for the record, not as verdicts): H1 R−BASE +1.2 (need +4: would FAIL); H2 R−F +2.4 (would pass);
H3 T4 code 100%, acc +16.7 (would pass). **H4 FAIL (valid): F−BASE −1.2** (need ≥ +2.2).
Why R's unparsed is high (exploratory, `unparsed_expl.py`, R1): 385/399 unparsed are programs; re-executed, 292 crash or
print nothing, 93 print a non-option value (wrong dates, numbers on logical_deduction). These are real failures of the code
format on text tasks, not a parser gap (they would score wrong under any scorer), concentrated on date (96/125),
temporal (77), logical_deduction_three (39), movie (38), tracking_seven (38).
**Main finding (exploratory): R did not learn routing; it learned "always write code".** Code share 86% on all tasks vs
BASE 15%, including tasks the label-free pick assigned to text (temporal 95%, logical_five 97%, geometric 100/46%).
It wins big where code is right (multistep 78→100, tracking3 45→78, colored 34→54, penguins 66→80, counting +11) and
loses where it isn't (date 49→13, logical_three 48→26, temporal 18→6, disambiguation 55→38). Final margin 19–20 (over the
~15 danger line). F (plurality labels, chosen code .28) went the other way: code share 15→6–9%, tracking −15 to −20.
DPO on mixed-format pairs moves the *global* format prior toward whichever format dominates the chosen side; per-task
format choice did not survive training in either arm.
Label-free routed system (exploratory, `route_expl.py`): use R on tasks the agreement rule picked as code, BASE elsewhere
→ 47.3 / 46.0 (mean 46.7, +2.2 over BASE; per-task oracle 51.6), still below CV10 47.4 (10 gens) and HG 56.3.
**Decision (per the pre-written rule's spirit: H1 not met, H4 failed): stop the format-choice-by-DPO line.** Keep the
10-gen hybrid vote as the BBH method. If revisited: train per-format models and route at inference, or condition on a
task-level format token, rather than hoping one DPO model learns per-task choice.
