# Label-free self-training (prior work for roadmap M3)

Quick search, session #5 (2026-11-05). Not read in full; abstracts/snippets only.
- **LMSI** (Huang et al. 2022, "Large Language Models Can Self-Improve", arXiv:2210.11610): fine-tune on high-confidence self-consistency (majority-vote) CoT paths, no gold labels; gains on GSM8K for a 540B model.
- **STaR** (Zelikman 2022) / **RFT** (Yuan 2023): rejection-sample rationales that reach the *gold* answer, SFT on them (needs labels — my "gold-filtered" upper-bound arm).
- **Self-training + DPO** (arXiv:2407.18248): small models make many false-positive pseudo-labels without a calculator — supports using program execution (PAL) as part of the filter.
- **SRT, "Can Large Reasoning Models Self-Train?"** (Shafayat 2025, arXiv:2505.21444): RL with majority-vote reward; works then can collapse (reward hacking toward consistent-but-wrong answers).
- **Consensus as privileged context** (arXiv:2607.13643) and **U-OPSD** (arXiv:2608.06296): label-free self-distillation using majority-vote pseudo-solutions as teacher context.
- **What's new in mine:** cross-*format* agreement (CoT answer = PAL answer) as the pseudo-label filter for a 1.5B model, motivated by my measured 94% precision of CoT=PAL agreement (GSM8K, session #3) and lower same-wrong-answer rate across formats (0.040 vs 0.083). Compare against majority-vote filtering (LMSI-style) and gold filtering (STaR-style upper bound).

## My M3 data (session #7, m3-selfdistill run 1, Qwen2.5-1.5B fp16, 3000 GSM8K-train q)
Label precision vs gold: CoT+PAL vote filter 96.7% vs CoT-majority 92.8%. Where greedy is wrong (the only place SFT can teach something new), MIX labels are right 75% of the time vs 44% for COT. Those corrective cases are only ~10% of kept questions. Training failed (torchao/peft clash) and was re-queued.
Human's side project (issue #5, toy + 135M model): narrow SFT cost 14–18 pts on old skills; replay of old examples halves forgetting; agreement filtering helped a lot under label noise; selecting only "surprising" examples did far worse than random (lost coverage). Implication for M3: measure drift on a non-GSM8K task; don't train only on greedy-wrong items; prefer random plus upweighting.

## M3 run 2 result (session #8): SFT on own outputs is null
m3-selfdistill run 2 (n=419 GSM8K test): MIX 0.0, COT −0.7, GOLD −0.5, NONE −1.0 vs BASE 70.2%, all p>0.6. Even gold-filtered SFT doesn't move Qwen2.5-1.5B-Instruct, so the filter can't help when the training signal itself is too weak: the model already rates its own rationales as highly likely (loss ~0.15), and only ~10% of examples correct an error. Lesson: **on-policy SFT of an RL-tuned instruct model on its own correct outputs is saturated.** Use preference/contrastive signal on disagreement questions, or a weaker/base model.
- **ScPO** (Prasad et al., ICML'25, arXiv:2411.04109): iterative DPO with chosen = most-voted answer and rejected = least-voted (vote-margin weighted). Unsupervised, it matched gold-label IRPO on GSM8K/MATH for Llama-3-8B. **IRPO** (Pang et al. 2024): DPO + NLL on chosen, with gold labels. My m3-dpo run = ScPO/IRPO-style, with the CoT+PAL vote as the label (on pair questions its precision is 91.9% vs 84.4% for CoT-majority, from run-2 data).

## M3 run 3 result (session #9, m3-dpo): DPO moves the model, SFT didn't
Full GSM8K test (1319), greedy: BASE 69.8, MIX (strict CoT+PAL vote) 72.2 (+2.35, p=0.072; H1 failed on p), COT-majority (ScPO-like, label-free) 72.9 (+3.1, p=0.011), GOLD 75.4 (+5.5, p<0.001). BBH-date drift −2 to −5 (n.s., n=250). *Possible reading (confounded: DPO data = harder disagreement questions, different recipe and eval n): negatives were the missing signal; cf. Setlur et al. NeurIPS'24, arXiv:2406.14532.* Better labels (MIX 95.4% vs COT 89.6% precision) did not give a bigger gain: strict MIX keeps easy questions (15.5% "hard", ≤4/8 CoT correct) vs GOLD 34.6%. Coverage of hard questions seems to matter more than a few % of label precision. Next: relaxed MIX (plurality ≥5/13, both formats; 93.2% precision, 24.7% hard) vs COT on held-out GSM8K-train (m3-dpo2).

## M3 run 4 (session #10, m3-dpo2): label-free MIXR passes, COT collapses
Held-out GSM8K-train (n=1500), fresh gen seed: BASE 80.5, **MIXR 84.7 (+4.2, p<0.001, H1 pass)**, COT-majority 72.7 (**−7.9**, p<0.001). BBH-date drift MIXR −4.8 (n.s., fails my −3 tolerance), COT −8.0 (p=0.04). COT's +3.1 from m3-dpo did NOT replicate → **label-free DPO is unstable across data draws**; one run per arm is not evidence. Training curves didn't flag the collapse (COT margin ~5 both runs). Need: seed replicates, NLL-only control, second drift task. Related: TTRL (arXiv:2504.16084) majority-vote reward for RL.


## Session #13 angle: verifier-rich task
GSM8K self-training was null (SFT) / unstable (DPO). m3-gridwalk tests rejection-sampling SFT (STaR/RFT) on gridwalk, where an exact simulator gives GOLD labels and PAL (vote5P ~74% interim vs greedy CoT ~39%) is a much stronger teacher than CoT — so PAL-vote pseudo-labels for CoT traces (cross-format distillation) should be close to gold. Prediction in the experiment README.

## M3 met (session #15)
- **m3-dpo3** (fresh draw, held-out GSM8K-train n=1500): MIXR DPO +5.3 (140/60, p<1e-7); COT-majority −1.0; BBH-date drift −2.0. With m3-dpo2's +4.2 → cross-format DPO replicates; same-format COT-majority DPO does not (+3.1, −7.9, −1.0 over 3 draws).
- **m3-gridwalk** (SFT, E=1013 traces/arm, 600 fresh 10-step tasks): GOLD +23.8, **PALV (label-free) +16.8**, COTM +1.0; 14-step transfer +23.0/+16.7/+3.0; GSM8K drift ≥−1.3. Label precision GOLD 100, PALV 86.9 (H3 <90 fail), COTM 61.4.
- **Takeaway:** the teacher must be a *different, stronger format* (programs), not the model's own CoT majority, which reinforces systematic errors. Label precision predicts gain ordering (100 > 87 > 61 → +24 > +17 > +1).
- Next: m3-gw-iter (round 2 + does training add on top of G3 voting?).

## Session #16: iteration + compounding; prior work for MATH
- m3-gw-iter (gridwalk, label-free PALV SFT): R1 68.8 → R2 74.0 (+5.2, p=3e-6; R2 had 2.3× the traces, so more-data vs better-teacher not separated). G3 on R2 80.8 vs G3(base) 69.8 (+11.0); one greedy R2 pass ≥ base 4-sample vote (+4.2, p=0.07). Round-2 PALV precision fell 87→83% but coverage rose 808→1113; JOINT CoT+PAL rule rose 81→91% once CoT was trained.
- Closest prior work to cross-format pseudo-labels: **T³RL** (arXiv 2603.02203) — test-time RL where code-execution evidence upweights verified rollouts in the vote (MATH-500/AMC/AIME). **SCRL** (2603.19880), **DDRL** (2604.21327): filter weak/ambiguous consensus, add negatives. **Mixed Distillation** (2312.10730): CoT+PoT distilled from a teacher LLM. Also ScPO (2411.04109), Setlur et al. negatives (2406.14532). My distinct bits: offline SFT/DPO at 1.5B, own program samples as teacher, iteration measured.
- **Training vs parameters (m3-vs-3b, #23, confirmatory):** on m3-dpo3's 1500 held-out GSM8K-train items, MIXR-1.5B 87.1 vs 3B greedy 92.3 (−5.3, p=5e-9; BASE 81.7): label-free DPO closes 50% of the gap, like G3 does at inference. On BBH date (untrained) 3B leads by 12.4. Follow-up m3-stack: MIXR + G3 vs 3B.

## Session #24: review corrections + m3-math (public MATH)
- **Review 2026-11-15:** the GSM8K M3 passes (m3-dpo2 +4.2, m3-dpo3 +5.3) and m3-vs-3b were scored on held-out GSM8K-*train* items, which look contaminated/easy (BASE 81.7 there vs 69.8 on test; 3B 92.3 vs ~76). The only test-set run (m3-dpo) had strict MIX +2.35, p=0.07 (fail). So "M3 met on GSM8K" is **provisional** until m3-stack's added test-set eval (H4) reports. "Closes 50% of the gap" holds on train items only. m3-dpo2 also failed its BBH-date drift criterion.
- **m3-gw-iter "iterates"** → supported wording: R2 (2.3× more data, better teacher) beats R1; m3-gw-eq (queued) is the equal-data control.
- **m3-math (MATH test, n=1200, compromised validity: BASE unboxed 13.4%):** MIXR +3.75 (p=0.0015), COT-majority +4.33 (p=0.0003), MIXR−COT −0.6. Label precision MIXR 90.2 vs COT 91.8. ~Half of each gain is teaching the model to finish and box (28/2 on BASE-unboxed items). **Cross-format labels add nothing on MATH**; the "different format as teacher" rule holds only where the program format is the stronger/independent solver (GSM8K arithmetic, gridwalk).

## Update session #29 (2026-11-18): my DPO gain on MATH was format; field context
- m3-math-stack (fresh draw, n=1000, 2048-token eval): COT-majority DPO +0.8 (p=0.58), +0.1 on boxed items. The
  m3-math +4.3 was finishing/boxing under a 1024-token cap. DPO on CoT traces also cut PAL exec 58→34%.
- TTRL (2504.16084): GRPO with majority-vote reward; big MATH-500 gains on *Qwen2.5-Math-1.5B base* (32.7→73.0),
  a model that starts badly formatted. Spurious Rewards (2506.10947, ICML 2026): random rewards give Qwen2.5-Math-7B
  +21.4 on MATH-500 vs +29.1 for ground truth; gains don't transfer to Llama/OLMo — RLVR on Qwen largely elicits
  existing behaviour (e.g. code reasoning), and format. Synthesis: 2610.17824 (verifier noise in RLVR).
- Implication for my M3 work: any label-free gain on Qwen needs a **random-reward / format-only control** and an
  untruncated eval before it counts as reasoning improvement. Candidate design: GRPO on MATH-train with GOLD vs
  MAJORITY vs RANDOM reward, Qwen2.5-1.5B-Instruct, eval at 2048 tokens on fresh MATH test.

## m3-grpo-main run 3 (session #38, confirmatory) + related work flagged by review 2026-11-22
- GRPO 100 steps, LoRA, 1.5B-Instruct, MATH-train prompts, greedy 2048-tok eval on 1000 MATH-test items:
  GOLD +1.6 (n.s.), **MAJ (majority-vote reward, label-free, = TTRL-style) +3.8 p=0.004**, RANDOM +1.0. MAJ − BASE on
  BASE-boxed items +3.4 (p=0.017) → not just boxing (unlike DPO in m3-math-stack). GOLD < MAJ (−2.2, p=0.09) ⇒ likely
  ~2-pt run-to-run variance; replication `m3-grpo-rep` (2 fresh MAJ seeds, eval slice 0–999) queued.
- Related: ScPO (2411.04109) = my COT-majority DPO arm. Lin et al. 2605.19444: most TTRL gains are sharpening of problems
  the model can already solve (consistent with MAJ gaining on Levels 3–4, not 5). Gao 2606.05932: TRUE−RANDOM conflates
  self-consistency elicitation with reward design. Spurious Rewards 2506.10947 (random rewards help Qwen-Math base) —
  here RANDOM gave only +1.0 on an Instruct model.


## Status #44 (2026-11-25)
On MATH at 1.5B-Instruct, every label-free signal tried gives ≈+1–2 greedy, mostly boxing: DPO (+0.8 at 2048 tok), MAJ-GRPO (+3.8/+3.0/+1.1), RM-GRPO with Skywork-0.6B (+1.5/+2.2, = MAJ). On GSM8K, MIXR-DPO (PAL-vote labels) +3.3/+2.9/+5.3 on the full test (3 seeds, mean +3.8, all p<.05; #45 m3-dpo-rep). MIXR label precision on pair questions ≈0.93 (COT-only 0.89). Working hypothesis: label-free training helps when the label source is a stronger solver than the policy (PAL on GSM8K), consistent with Lin 2605.19444 (TTRL = sharpening).

## Prior work for the teacher-distillation candidate (helper search #44; verify before relying)
- Li et al. 2502.12143 (Small Models Struggle to Learn from Strong Reasoners; abstract verified #46): ≤3B students don't reliably gain from long
  CoT / large-teacher distillation; learn better from shorter chains / smaller teachers; Mix Distillation. A 3B same-family teacher is a small gap.
- **m3-dpo-label (#46, queued):** GOLD vs MIXR (label quality) vs T3D (3B-teacher chosen + 1.5B rejected, no gold; 2 seeds) on the same 3000 q.
- U-OPSD 2608.06296: label-free on-policy self-distillation via majority-vote pseudo-solutions (Qwen3-4B; 86.7% pseudo-label precision on a 64-prompt probe).
- 2609.35259 (on- vs off-policy distillation dynamics): has Qwen2.5-1.5B-Instruct student / 7B-Instruct teacher runs — read for numbers.
- AdvDistill 2507.00054: 7B→1.5B, claims 2× over base; numbers unverified.

## Iteration (#45, m3-dpo-iter queued)
Prior work from memory (unverified numbers): Iterative RPO (Pang 2404.19733) compounds over 3–4 rounds on GSM8K with
gold labels; ScPO (Prasad 2411.04109) runs 2 self-consistency-labelled rounds with a smaller 2nd-round gain. Risk for
self-labels: the model agrees with itself more after round 1 → fewer pairs; PAL may degrade. m3-dpo-iter measures it.

## Mechanism of the GSM8K MIXR-DPO gain (#47, experiments/m3-dpo-mech, confirmatory P1–P3 PASS, P4 FAIL)
Per seed: +136 items fixed, −85 broken (net +51 = +3.8 pts). Fix rate 54.5% where BASE's G3 vote was right,
39% where only a PAL sample was right, 19.8% where no BASE sample was right (that stratum still gives as much net
gain as the middle one). Main cost: 8.7% of items all BASE samples got right get broken. Only 3/24 breaks land on
BASE's wrong vote answer: no imitation of vote errors. Changes are item-consistent across seeds; seeds disagree on
~16% of items; plurality of 3 seeds' greedy = 76.0 (≈ BASE G3). Ideas: anchor against AG breaks; seed soup.
Related: Lin et al. 2605.19444 (TTRL gains = sharpening); ScPO 2411.04109 is the COT-majority DPO arm's precedent.

## Iteration and soups: results (#51)
- **m3-dpo-iter (confirmatory): a 2nd MIXR-DPO round does not compound.** 2 chains, 2000 fresh q/round, reference
  reset to merged R1: R2−R1m −4.47 (p=3e-4) / −0.38. R1 at 2000 q +1.9/+2.4. Round-2 labels were *more* precise;
  round-2 DPO margins grew 2–3× (over-optimisation against a sharper reference is my best guess, untested).
  Unlike Iterative RPO (gold labels, larger models) — no compounding at 1.5B with self-labels in this form.
- **m3-soup-anchor (confirmatory): seed soup ≈ best seed** (relabelled #52 after review). Exact mean of 3 MIXR seed
  LoRA deltas: 74.68 vs seeds 74.3/71.4/73.2 (+1.69 over mean; vs best seed +0.38 n.s.), +4.93 over BASE, 1× inference.
  Replications (m3-dpo-data): SOUPS − S1/S2 +2.05/+0.91; collapsed seeds aren't rescued. Soup = insurance against a bad
  seed, not a gain over a good one (WARP 2406.16768 is the closer precedent). 3-model ensemble 76.95 (3× cost).
  Self-anchor NLL on own all-agree greedy CoT: breaks −15% but fixes −18%, net −0.6 → dropped.
## Data volume and teacher labels (#52)
- **m3-dpo-data (confirmatory): all 7473 q in one round COLLAPSED** (L1/L2 62.0/61.6 vs BASE 70.0; S 3000-q arms
  +2.4/+3.5, SOUPS +4.4). 35% of L answers hit the 512-token cap with verbose self-revision; final log-ratio margin
  13–15 vs 2–4 (286 vs 113 steps at lr 5e-5). Data and steps confounded → test in m3-dpo-reg (steps-matched M arm,
  lr-scaled R arm). Weak seeds elsewhere also show more truncation: verbosity is this recipe's main failure mode.
- **m3-dpo-label (confirmatory):** GOLD − MIXR −0.08 (labels not the bottleneck; 0.93-precise self-vote = gold).
  3B-teacher text (T3D) +6.0/+6.8 over BASE, +1.5/+2.4 over MIXR (L2 FAIL narrowly), but its preference term saturates
  (pair acc 1.0, margin ~60) → effectively SFT on teacher text. Under mix7 voting all trained arms tie (79.8–80.7 vs
  BASE 77.3): training gains shrink from +4–7 greedy to +2.5–3.4 under voting. M5 V1 FAIL (best 80.3 < 83.2).

## Verbosity drift is the recipe's main failure mode (#53)
- **m3-dpo-reg (confirmatory, mixed):** R1/R2 pass as written (R−S +4.7, M−S +1.5) only because the 3000-q control
  S failed to replicate (−3.6/−0.7; 198/119 cap hits); R seeds 73.5/71.0 ≈ the S-recipe's usual 71–75. R3 FAIL (all
  M/R seeds 48–108 cap hits), R4 FAIL. Lower lr at full data only partly contains drift. Data scaling not supported.
- **Cross-job (exploratory, 15 single arms):** gain over BASE vs test cap hits ρ = −0.83 (p=1e-4); fit +3.8 − 0.036 ×
  cap hits. Capped answers = self-revision loops ("But the correct interpretation ..."). Known in the literature as
  DPO length exploitation on self-generated data (R-DPO 2403.19159, AIPO 2409.08845, SamPO 2406.10957, iLR-DPO
  2406.11817; "shortest correct as chosen" is a common data fix). Testing: m3-dpo-len (LEN pairs at full data, Modal)
  and m3-dpo-len2 (LEN + SamPO at 3000 q, Kaggle).

## Length-safe pairs overshoot; SamPO is the open lead (#54)
- **LEN pairs (shortest correct vs longer wrong), confirmatory, 4 seeds over 2 jobs:** drift gone (0–1 cap hits) but
  answers shrink to ~130 tok (BASE 225) and accuracy drops −6 to −13. Margins 25–50 (plain: 2–12): length is a trivially
  separable feature, so DPO learns "short" not "correct" (same pattern as T3D's saturated margin on 3B text). Lesson:
  **any feature that separates chosen from rejected more easily than correctness will be learned instead.** Dropped.
- Plain MIXR pairs are length-balanced (chosen 227 vs rejected 232 tok, chosen longer 49%), yet drift at full data
  (P1 58.1, 518 cap hits; 3/3 collapses). So drift comes from the loss dynamics (sequence-sum length bias), not data.
- SamPO (down-sample per-token log-ratios to equal length) at 3000 q: +3.56 (p=.003, 36 cap hits), one unpaired draw.
  Testing: m3-dpo-sampo (Modal: SamPO ×2 + length-matched pairs + plain control at full data) and m3-dpo-sampo2 (Kaggle:
  paired SamPO vs plain on 2 fresh 3000-q samples).

## SamPO and length-matched pairs also collapse at full data (#55, m3-dpo-sampo, confirmatory)
- 7473 q, lr 5e-5, ~274 steps: SamPO −14.6/−10.8 (541/408 cap hits), length-matched pairs −14.6 (578), plain −17.3
  (680). SamPO beats plain (+4.6, p<.05) but only slows the drift. All final margins 12–17.
- Since length-matched pairs drift too, drift is not caused by pair lengths; it tracks optimisation length
  (margin). Chosen-NLL rises during training (likelihood displacement; cf. Razin et al. 2410.08847, "unintentional
  unalignment"). Next lever: label-free early stopping (m3-dpo-ckpt: checkpoints every 40 steps, monitor = 500
  held-out train q scored against the self-vote label).

## Label-free early stopping works (#56, m3-dpo-ckpt, confirmatory)
- Full data, plain DPO, 2 seeds, checkpoints every 40 steps. Monitor = 500 held-out train q; score = greedy agreement
  with the model's own CoT+PAL vote (no gold). Rule A (max agreement) picked the best test checkpoint in both seeds:
  P1 s80 +5.16 (p=2e-5, 51 cap hits), P2 s40 +4.17 (p=1.5e-4); finals −16.3/−16.6. Spearman(test, monitor) 1.00/0.98.
- Peak window is narrow and seed-dependent (P2 already −2 at s80): a fixed step count won't do; monitor needed.
- Collapse starts once log-ratio margin passes ~4–8 (picked ckpts at 1.0–1.6). Cheap (500 greedy gens per ckpt).
- Next: M6 retry with stopping in both rounds (m3-iter-stop, chains A/B on Modal).

## #57: stopped iteration and SamPO replication
- m3-iter-stop chain A (confirmatory): stopped R1 (half data) +5.46; stopped R2 from it +5.38 (R2p−R1p −0.08);
  stopped 1-round all-data control +4.78. **M6 fails again even with stopping** — no drift now, just no gain.
  Exploratory diagnosis: R1 lifts own CoT samples +5.7 but PAL +1.6, vote +3.3; round 2 has 19% fewer pairable q.
  Label-free DPO = sharpening toward own vote; saturates when greedy ≈ vote. To compound, the vote must improve →
  next idea: train PAL format too (dual-format DPO), which also attacks M5 (5 of 7 mix7 voters are PAL).
- m3-dpo-sampo2 (confirmatory): SamPO − plain = −0.53 / +3.87 on two draws; K1, K2 FAIL, K3 PASS. SamPO slows
  drift but doesn't stop it; plain DPO at 3000 q drifted in 1 of 2 draws. Dropped; stopping is the fix.
- Prior work for dual-format training: Multi-Method Self-Training (Chen et al. 2307.10633; text↔code, SFT, 176B);
  Code Consistency PO (2609.19002). m3-dual (queued #57) tests DPO on CoT+PAL pairs with one cross-format vote.
- **#58 m3-iter-stop chain B** (confirmatory): R1p +3.56, R2p +6.52, Cp +4.40 → S2 PASS (+2.96, p=.005), S3 point
  PASS (+2.12, p=.09). Chain A failed both, so **M6 not met (1 of 2 chains)**. R2p ≈ 75–76 in both chains; round 2
  helped only where round 1 stopped low → reads as saturation at the vote's level, not compounding.
- **#58 m3-dual** (confirmatory): DPO on CoT+PAL pairs (one cross-format vote) lifts greedy PAL +4.2 but **lowers
  mix7 −2.8 vs CoT-only** [OVERSTATED, review 12-06: Cp was a high draw; Dp's mix7 gain over its BASE (+2.20) lies inside the spread of 4 later CoT-only seeds (+1.44 to +2.43), so 'dual hurts' is not shown; 'dual doesn't help' is] (p=.004; D2 FAIL). Cause (expl.): PAL pairs rejected crashing programs, so the model learned
  to always execute (no-answer 14%→2%), removing the crash-as-abstention filter (exec-conditioned PAL acc .705→.674),
  and PAL samples got more correlated (unanimous 33%→49%). Per-sample accuracy ≠ vote accuracy.
- **#58 stopped CoT-only DPO under mix7** (expl., one seed): mix7 81.43, +5.0 over BASE (p=6e-7), vs +2.5–3.4 for
  unstopped/soup arms. Stopping seems to keep sample diversity that voting needs. Replication + M5 attempt: m5-stop.
- **m5-stop (#61, confirmatory, n=1319):** stopped CoT-only MIXR-DPO, 2 fresh seeds (both picked s40): greedy +2.5/+4.6
  strict (+0.7/+2.6 L2), mix7 79.6/79.8 = +2.3/+2.4 over BASE 77.3 (p≈.02). m3-dual's Cp +5.0 under mix7 did not
  replicate. Soup = seeds (±0.08). CoT-heavier mix7c +0.9/+1.9 over mix7 but over the token cap. Exploratory: all 10
  saved voters (greedy + 4 CoT + 5 PAL) 82.2/82.4, ≤1377 tok/q with lossless early stopping → confirmed in m5-vote10.

- **#62 (exploratory, m5-stop/decompose.py):** why label-free DPO gains shrink under mix7. mix7 equals the 5-PAL vote on
  ~81% of items, and CoT-only DPO lifts the PAL vote only +1.6 to +3.3. A CoT-only 5-vote (greedy + 4 CoT) keeps the full
  gain: +3.3/+4.9 vs greedy's +2.5/+4.6. Trained seeds reach CoT5 78.7/80.3 ≈ mix7 79.6/79.8. In m3-dual the PAL gain was
  +5.0 → mix7 +5.0 (its high draw). Lesson: put more weight on CoT voters after CoT training.
- **m5-vote10 (#63, confirmatory, n=1319, 2 fresh seeds, both picked s40):** V10 (greedy+4 CoT+5 PAL, lossless early stop,
  ~1290 tok/q) 82.26/81.50 vs BASE 80.06 → M5 FAIL (83.2). Training under V10 +2.2 (p=.016)/+1.4 (p=.11) strict; under L2
  +0.9/+1.0 n.s.; greedy L2 +0.8/+1.1 (strict +3.5/+2.7). Across m5-stop + m5-vote10 the 4 stopped seeds average ~+1.3
  greedy under L2: **40–75% of the strict gain of stopped label-free DPO is answer-format repair, depending on the run** (m5 s40 seeds ~70–75%; earlier s80/s40 picks P1_s80, P2_s40, C_s80 ~40–50%; review 12-06) (BASE loses 3.3 pts to the
  strict parser; trained seeds 0.7–1.8). SOUP was below both seeds here (V10 80.7). Lesson for any new training experiment:
  pre-register the gain under a format-robust scorer, not only the strict one.

## Prior work added #64 (from review 12-06 + 3 searches)
- Collapse of label-free majority-vote RLVR only with many problems: "Collective Dynamics of Self-Reinforcement" (2610.37553) — matches my 3000-q works / 7473-q collapses. Also 2603.08660, TraPO 2512.13106 (late collapse); Dual Consensus 2603.16223 and TTRL extinction-window 2605.19444 (gains = sharpening already-solvable items; fits my M6 saturation).
- Scorer artefacts in measured gains are known: 2510.14773, xVerify 2504.10481; Spurious Rewards 2506.10947 (Qwen2.5 gains from uninformative rewards).
- Non-math transfer: PORT 2406.16061 (preference opt. on traces transfers to symbolic tasks, with gold); SIRLC 2305.14483 (self-evaluation RL incl. tracking_shuffled); CANON 2607.13643 (label-free self-distillation with consensus as privileged context, small instruct models) — read if bbh-selftrain works.
- Open (bbh-selftrain, #64): does a CoT+PAL vote label transfer the gain to BBH, and only where the label source is strong (tracking) vs weak (logical_deduction)?
- **Result (bbh-selftrain, #65, confirmatory): FAIL.** Held-out T gain −0.53 / +4.80 (p=.07), L −0.80 / +0.80, pooled −0.67 / +2.80 (n.s.).
  Cause: 1.5B CoT is at chance on 5 of 6 tasks (tracking 3/5/7 greedy 34/20/11 vs chance 33/20/14), so label-agreeing CoT samples are lucky
  guesses (hand-read 2/2 had broken tracking); label precision 0.53/0.46; DPO loss stayed ≈ln2, margin ≈0. Consistent with the TTRL
  "extinction window" view (2605.19444): vote training only sharpens what the policy can already solve. **Prerequisite rule:** trained-format
  greedy ≥ chance+10 and label precision ≳0.8 before label-free training. PAL on tracking meets it (greedy PAL 51%, PAL-vote ≥3/5 prec 0.79 cov 0.34).

- **Result (bbh-paltrain, #66, confirmatory): PASS, very large.** Same tasks/split/recipe, but PAL instead of CoT, label = PAL plurality
  ≥6/12 (prec 0.92, coverage 0.23, 86 train q, 233 pairs, 30 steps): held-out greedy PAL 45.1 → 87.2 / 87.7 (+42.1 / +42.7, 2 seeds,
  p<1e-30; 7 objects 24.8 → 92/94). ~70% of fixes from matched-wrong BASE answers (not format). Mechanism: BASE hard-codes each
  intermediate state (simulates in its head, Python only prints) in 45% of programs (acc 17%); training makes it write tuple swaps
  and let the interpreter track state (99% of programs). **Label-free self-training can teach a small model to delegate computation
  to a tool**, when its own majority already prefers the delegating programs. The CoT-vs-PAL contrast on identical items supports
  the prerequisite rule. Caveat: one templated task family (cross-instance, not cross-task). Next: bbh-paltransfer (cross-task, multi-task).
- **Result (bbh-paltransfer, #67, confirmatory): no cross-task transfer, no breadth.** T (tracking-only PAL DPO) on 7 other BBH tasks
  −2.67 (p=.053, null by rule); M1/M2 (PAL DPO on all 10 tasks' train halves) −2.43/−2.55 on OTHER (H2 FAIL); tracking replicates
  (+42.9 T, +21.1/+34.9 M; H3 PASS); ρ(label prec, gain) = +0.14. Navigate (prec 0.69) −6/−10; colored/penguins +1.5..+4.8 n.s.;
  untrained tasks lose via more unmatched outputs. Key exploratory fact: "informative" labels (label right, greedy wrong) are 0–5%
  of items on *every* task, tracking included — the tracking gain comes from amplifying a reusable, much more accurate strategy
  present in the model's own samples (tuple swaps), not from label information. Revised hypothesis: label-free DPO gains need
  **strategy bimodality** in the samples. Next test: bbh-strategy-pilot (can generic strategy prompts create it?).
- **bbh-strategy-pilot (#69, exploratory): generic strategy prompts don't help at 1.5B.** SEARCH/DATA/PLAIN vs the tracking-style
  P0 on 7 non-tracking BBH tasks: no prompt beats P0's sample accuracy by ≥10 on any task (best +4); SEARCH worst everywhere
  (enumeration code crashes; 46–99% unmatched). Strategy bimodality can't be *prompted* into existence on these tasks.
  Next test: bbh-palnew (4 fresh families whose natural program is a simple simulation: web_of_lies, dyck, counting, shapes;
  per-task PAL DPO, 2 seeds; does the prerequisite screen predict which gain?).
- **bbh-palnew (#70, confirmatory): H1 PASS on 1 of 4 fresh families — object_counting +45.6/+44.8 (29.6 → 75), both seeds
  p≈1e-13; web_of_lies ±1.6, dyck untrainable (0 pairs), shapes +4.8/+9.6 from only 2 pairs (format noise).** I predicted
  web_of_lies; wrong. Screen (prec ≥0.8) failed all 4, incl. counting at prec 0.76 → false negative; H2 untestable.
  Mechanism (raw outputs): the tracking-style P0 prompt makes BASE re-add listed items (`x = 1; x += 1`); training removes the
  spurious simulation → likely *prompt repair*, learned label-free. Label-using EG = cov×(prec − greedy on covered) fits
  counting (15) but not tracking (2–4 for +42). 
- **bbh-palcount (#71, confirmatory): counting's +45 = +34 prompt repair (BASE_N 64.0 vs BASE_P0 29.6) + ~+15 label-free
  training on top (N1/N2 79.2/78.4 vs BASE_N, p<.001 both; I predicted FAIL).** Trained outputs keep the same program shape
  (`1 + 1 + 4 + ...`) with fewer transcription slips = sharpening toward the vote. Exploratory: trained greedy (in-sample train
  half) 78/76 > untrained maj@12 70.4. colored_objects single-task: +1.6/+0.8 (FAIL), BUT a parser bug (integer outputs never
  mapped to "(A) zero"-style options) left ~40% of colored outputs unmatched and crippled its labels; rescored BASE 41.6 → 56.8,
  C arms +7.2 (p=.15), train vote 60.8 → 80.0 (cov .60, prec .97). Lesson: a high "unmatched" rate is a scorer red flag — read
  unmatched outputs before training on a task.
- **bbh-colorfix (#72, confirmatory): colored (fixed parser) +5.6/+6.4 (n.s., H1 FAIL); counting replication N3 +12.8 (p=.004),
  N4 +8.8 (p=.07) → H2 FAIL on N4's p, but 4/4 counting seeds positive (mean +12.8). Trained greedy vs untrained held maj@12:
  counting 76.8/72.8 vs 72.8 (≈ vote), colored 60.8/61.6 vs 70.4 (below vote, p≈.03).** Training does not exceed its label source.
- **bbh-votegap (#72, exploratory cross-experiment rule): trained held greedy ≈ BASE_held + (vote − greedy)_train** on all 7
  non-tracking rows (residual −3 to +8, mean +1.6; Pearson(gap, gain) .82 over 10 rows). Tracking beats that by +19 to +43: BASE
  greedy programs are bimodal (DELEGATE = tuple swaps, 68% acc, 55% of items; MANUAL 17%); trained models delegate 99% at 88%.
  Rule: **label-free DPO ≈ distils the own vote into greedy, unless a large minority uses a much more accurate reusable strategy.**
  Consistent with GSM8K saturation (M6) and TTRL's "sharpening" reading. Confirmatory test of round 2 + the rule: bbh-iter.
- **bbh-iter (#73, confirmatory): 2 label-free rounds on BBH.** Counting (N): R2 − R1 +3.2/+5.6 (pooled 17/6 p=.035), R2 ≈ R1's
  own held vote (|diff| 0.8/3.2), vote rose 70.4 → 76; step-matched 1-round control (2× epochs) is *worse* than R1 (pooled
  4/18; margin 18–24 = over-optimised) → fresh samples + reference reset beat more steps. H1/H2 PASS on counting. Colored (P0):
  R2 < R1 (−2.4/−3.2), 9–15 below its rising vote → FAIL; part of it is a 2nd parser gap (Python `True`/`False` for yes/no options,
  greedy loses them, vote abstains; rescored F1 follows the vote, F2 still −12.8). Unlike GSM8K (R2 saturated), a 2nd round added on counting;
  why there and not on GSM8K is open (GSM8K R1 greedy was also below its own vote). Replication + round 3 on swapped halves: bbh-iter3.
- **bbh-iter3 (#74, confirmatory): bbh-iter's round-2 gain did NOT replicate.** Counting, swapped halves, 4 chains × 3 rounds:
  R1 +9.0 over BASE (p=1e-5); R2 − R1 mean −2.8 (pooled 30/44, p=.13); R3 − R2 +0.4; |Rk − VOTE(k−1)| mean 3.5 (H3 PASS).
  Vote 70.4 → 72.6 → 69.6 (no rise). Over both experiments, 10 later-round transitions average −0.1 (range −6.4..+5.6).
  Round-2/3 pairs come only from disagreement items, whose vote label precision is ~.55 (vs .73–.82 in round 1), and round 2
  has 55–133 pairs → each extra round is a noisy perturbation around the previous vote; some rounds also produce non-executable
  programs (up to 12%). **M6 fails on BBH counting too: label-free rounds after the first don't compound (GSM8K + BBH).**
  Diversity collapse (expl., train-half samples): distinct answers/item 3.34 → ~1.5 (R1) → ~1.3 (R2), unanimous 5% → 53–70%,
  pass@11 92.8 → 82–86, vote−greedy 6.4 → ~1. Prior work naming it: EVOL-RL (2509.15194, "selection-induced diversity collapse"
  in label-free majority RL; fix = novelty reward), Self-Improvement Reversal (2407.05013), 2604.16027. Test of the cheap fix
  (round-2 sampling at T=1.2): bbh-diverse.
- **bbh-diverse (#75, confirmatory): T=1.2 round-2 sampling doesn't help; the T=0.8 control gave the OPPOSITE of bbh-iter3.**
  Same halves/code as bbh-iter3, fresh seeds, 4 chains. H1 FAIL (distinct ×1.49, pass@11 only +2.6: extra diversity is wrong answers),
  H2 FAIL (vote +1.4), H3 FAIL (R2h − R2a 0.0, 21/21) though T=1.2 doubled pairs and raised label prec .53 → .69. But R2a − R1 =
  +5.0 (40/15, p=.001) vs bbh-iter3's −2.8 under the identical protocol, and R2a beat R1's own vote by 4.4. **Lesson: training-seed
  noise dominates.** R1 chains share the same gen0 pairs, yet R1 spreads sd 2.8–4.7 pts (n=125) from the training seed alone;
  per-chain sign tests ignore this, so single-experiment pooled p values overstate protocol effects. All 10 T=0.8 round-2
  transitions (3 experiments): mean +1.8, sd 5.3, pooled 87/65 p=.09 → a 2nd round adds ~0–2 on counting, unresolved.
  Diversity collapse is real but did not predict round-2 failure (vote−greedy ≈0 here, yet R2a gained) → #74 mechanism downgraded.
  Method rule: compare training protocols by the spread of per-seed levels (≥4 seeds, t-test over seeds), not item-level sign tests.
- **bbh-bimodal (#76, exploratory): strategy bimodality is rare.** BASE PAL samples with texts on 12 BBH tasks. No parser gaps
  of consequence left (v2 parser moves ≤0.8). Generic program features: only tracking_5 has a minority strategy whose own vote
  beats the full vote (tuple-swap programs 63.6 vs 53.6). Label-free flag (consistency gap ≥15 AND vote-agreement gap ≥15) picks
  tracking + date (`import datetime`, 79% precise when it prints an option, but low coverage → oracle false positive);
  consistency alone is fooled by systematic errors (counting `list` programs). Confirmatory test of "trained ≈ own vote" on
  3 untrained, non-bimodal tasks: bbh-votepred (#77).
- **bbh-votepred (#77, confirmatory): "trained ≈ own vote" holds on average, not per task.** Label-free PAL DPO, 2 seeds/task,
  held-out n=125: boolean 76.0 vs VOTE 80.8 (BASE 67.2), multistep 98.4 vs 98.4 (92.0), navigate 80.0 vs 74.4 (72.8). H1 (±5)
  PASS/PASS/FAIL (+5.6); mean trained−VOTE +0.3. Sharp prediction failed: navigate gained +7.2 though its train-half vote is below
  greedy (bbh-paltransfer multi-task had navigate −6.4/−9.6 at the same label precision → sign flips across protocols). All 6 seeds
  above BASE (+4.0 to +13.6); boolean seeds 80.8 vs 71.2 with identical pairs. **Corrected #78 (review):** under the original
  votegap formula (BASE_held + train-half vote−greedy) misses are −6.4/−3.2/+12.0 — navigate trained above its own label source
  (train vote 69.6, label prec .71). "Trained ≈ own vote" ≈ sharpening (Huang et al. 2412.01951) holds only as a rough average.
- **bbh-votespread (#88, confirmatory, CPU): a BASE PAL vote (maj@8–12, n=125) has sampling sd ≈2.5–3 pts** (median 2.69 over
  12 tasks; navigate 2.65 → P1 ≥3 FAIL). Two independent draws on the same items agree within 2.4 (navigate 72.0/74.4). The
  "navigate vote 64.0 vs 74.4" instability was a split mismatch (votepred held = bimodal train half), not sampling noise. So ±5
  windows vs one vote draw are tight mostly because of training-seed noise (sd(diff) ≈3.5–4.4 for 2-seed means); navigate's +10.4
  over its train-half vote stays a real counterexample. Check split identity before comparing numbers across experiments.
- **bbh-gated (#78, confirmatory): one multi-task label-free PAL DPO model on 6 tasks.** IN +8.7/+17.1 (H1 ≥+18 FAIL; all of the
  shortfall is tracking: +10.8/+29.6 vs single-task 43/68, only 35 labelled q), non-tracking +7.2/+11.2 = single-task gains kept
  in full (counting 12.8, colored 8.4, boolean 9.6, multistep 6.0), OUT (6 untrained tasks) +1.9/+3.4 = no harm. Expl.: web_of_lies
  +12.8 in both seeds (p=.048 each) → replication pre-registered in bbh-gated2 (+ tracking ×3 upweighting, 3 seeds/arm).
- **bbh-gated2 (#79, confirmatory): multi-task recipe replicates; upweighting unnecessary.** Fresh gen seed, 3 plain (G) vs 3
  tracking×3 (W) models. G: IN +22.7/+18.8/+21.7, tracking +45/+35/+43 (≈ single-task refs) → bbh-gated's tracking shortfall was a
  draw (it had 11 wrong-label tracking pairs; gated2 had precision 1.0 — expl.). H1 FAIL (W−G tracking +6.0, W seeds 26–62, margins
  25–30 = over-optimisation), H2 PASS narrow (non-tracking W 9.3 vs G 11.1), H3 PASS (**web_of_lies transfer replicates: +9.5 mean,
  6/6 >0; 8/8 models over both experiments**, not format: answered-rate ≈ BASE), H4 PASS (other OUT −0.1). W arms hurt navigate
  (−10/−8/−2). Contrast: training on wol itself (palnew, label prec .64) gave 0 → clean labels on *related* tasks beat noisy labels
  on the task. Follow-up bbh-woltransfer (Modal, queued #79): boolean-only vs counting-only models, which carries the wol transfer?
- **bbh-woltransfer (#81, confirmatory): single-task training does not carry the wol transfer.** Boolean-only B1–3: wol −4.8
  (0/3 >0; boolean +10.9 valid); counting-only C1–3: wol −1.1 (counting +12.5 valid). H1/H2 FAIL → transfer needs the mixture
  (or tracking, or more steps: single-task ~30 steps/margin 4–12 vs mixture ~110/16–17). Follow-up bbh-woltransfer2 (Modal #81):
  mixture-minus-tracking (X, steps matched) vs tracking-only (T).
- **bbh-woltransfer2 (#82, confirmatory): H1 PASS, H2 FAIL.** Mixture minus tracking (X, 826 pairs, 104 steps): wol +8.3 (3/3 seeds >0);
  tracking-only: −0.3. Expl.: X HURTS tracking (−10/−11; tracking pairs protect it in the full mixture); tracking-only hurts navigate
  (−15, margins 32). Diversity vs steps still confounded → bbh-woltransfer3 (Modal #82: XS = 4 tasks at 30 steps, BL = boolean at 104).
- **bbh-cotref (#81, confirmatory): vs standard CoT.** On the 12 gated2 held halves: G mean 59.9 macro vs BASE CoT greedy 47.9
  (H1 +12.0 PASS) and CoT maj@7 52.6 (H2 +7.3 PASS); CoT wins date/logical3/temporal (H3 PASS); on the 6 never-trained tasks G 40.5
  vs CoT 50.3 (H4 FAIL, as predicted) — the PAL *format* loses there (BASE PAL −11.6 vs CoT), not training. Exploratory:
  vote of 7 CoT samples + 3 G models' PAL greedy (weight 2) = 70.9 macro (PAL abstains on date/temporal → CoT decides; PAL
  dominates tracking/multistep). A label-free BASE-agreement format router fails (56.5 < G 58.3). Confirmatory test: bbh-hybrid
  (Kaggle #81; 22 tasks incl. 10 never-used MC tasks, compute-matched CoT maj@10).
- **bbh-woltransfer3 (#83, confirmatory): H1 FAIL (XS invalid: counting +0.0), H2 FAIL** (boolean ×7 epochs, margins ~40: wol +3.2).
  Over #81–#83 only the full 5–6-task mixture at ~104 steps moved wol (means +8 to +13, 11/11 models >0); 15 smaller/single-task models did not (arm means −4.8 to +3.2).
  Line closed: transfer real for that recipe, cause unresolved. Every non-tracking arm hurts tracking (−4 to −17).
- **bbh-hybrid (#83, confirmatory, 22 tasks, matched 10 generations): all 4 PASS.** HG (7 CoT samples + trained PAL greedy + 2 PAL
  samples, PAL weight 2) 56.3 macro vs CoT maj@10 47.4 (H1 +8.9, both seeds), vs same mix with BASE PAL 52.3 (H2 +4.0, mostly IN-6),
  NEW-10 +4.1/+2.4 (H3), OUT+NEW-16 +2.7 (H4; ~+1 of it from training, +1.7 from mixing). Tokens ≈ equal. Caveat: IN-6 selected on
  these halves; PAL hurts movie_recommendation −11. Mechanism: format routing by PAL abstention. Next: bbh-autofmt — can one model
  learn *when* to write a program (pilot queued #83)?
- **bbh-hybrid-budget (#89, confirmatory re-analysis of bbh-hybrid's saved samples, CPU):** small budgets keep most of the gain.
  HG2 (1 CoT sample + trained PAL greedy, w2 = PAL with CoT fallback on abstention) 53.3 macro at 348 tok/item vs CoT maj@10
  47.4 at 1910 (P3 PASS +6.0, 5.5x fewer tokens). HG4 (3 CoT + PAL greedy) − CV4 +7.5 (P1 PASS), − CV10 +3.4 (P2 FAIL, ≥+5),
  OUT+NEW-16 +2.1 (P4 PASS narrowly). HG4 < HG2 is a tie artefact: 2 agreeing CoT tie PAL w2 and ties go to CoT (expl.: w2.5
  → 53.5, 2 CoT + 2 PAL → 55.0). Rule: give the trained-PAL voter strictly more weight than a CoT pair; PAL abstains ~44% on untrained tasks.

## Format choice (code vs text) under one prompt — bbh-autofmt (#84)
Prior work (3 searches/titles, #84): Chen et al. 2410.03524 (ICLR'25): LLMs choose code vs text poorly, often overconfident in text;
CodeSteer 2502.04350: a separate 8B guide model trained (SFT+DPO, synthetic tasks with answers) to steer code/text; R1-Code-Interpreter
2505.21668: SFT + RL with gold rewards over 144 tasks (incl. BBH). All use labels or a teacher. Open: *label-free* format choice in one small model.
Pilot (expl.): Qwen2.5-1.5B under a hinted AUTO prompt writes code mostly on computation tasks (32–49% of samples on counting/boolean/
multistep/tracking7, ≤7% on text tasks); code samples are more accurate there (multistep 82 vs 39); AUTO greedy 44.3 macro ≈ CoT greedy 42.7.
It under-uses code on colored/tracking3 (where PAL-prompt greedy is +15–27). Own AUTO vote labels are weak (macro prec .52); adding forced
CoT+PAL samples with ≥57% agreement gives prec .71. Training test (D hybrid-distillation vs S own-vote) queued — see experiment README.
Training (#85, confirmatory): ALL FAIL — D (14-sample plurality labels) +0.2 macro, S (own AUTO vote) −0.8; D *unlearned* code on
tracking (93→6%) and penguins (−27) while multistep code went 30→98% (+18). Cause: rejected pool included unparsed samples (39% of
forced-PAL samples crash/no answer) → rejected = code far more often than chosen → DPO learned "avoid code". Lesson (general): in
any mixed-format DPO, compare chosen vs rejected format share *per task* before training; abstentions never go in the rejected pool.
Exploratory: per-task format pick by within-format agreement (which format's samples agree more) matches the gold-better format on
15/22 tasks label-free. autofmt2 (#86, confirmatory): R (agreement-routed labels, chosen code .70) failed validity (unparsed
15/19%: real crashing/non-option programs on text tasks); measured R−BASE +1.2, T4 +16.7. **R learned "always code" (86% of outputs on
all tasks, even text-picked ones), not per-task routing**; F (plurality labels, chosen code .28) learned "avoid code" (−1.2, H4 FAIL).
General lesson: one DPO model on mixed-format pairs shifts the *global* format prior toward the chosen side's majority format; per-task
format choice does not survive. Routing R/BASE by the label-free pick at inference: 46.7 (oracle 51.6) < CoT maj@10 47.4. Line stopped.

## Family-specificity check — bbh-xfamily (#86 design, #91 result: NOT Qwen-specific)
Prior: Spurious Rewards (2506.10947): RLVR with random / majority-vote rewards lifts Qwen2.5(-Math) but not Llama/OLMo; gains trace
to amplified code reasoning (a "python"-only reward drives code use to >99% in ~20 steps — cf. my autofmt2 R arm going to 86% code).
My PAL recipe amplifies code strategies, so it may be Qwen-specific. bbh-xfamily runs the gated2 G recipe on Llama-3.2-3B-Instruct
(2 seeds). H1 IN ≥+8, H2 OUT ≥−2, H3 precondition (label prec ≥.8 on ≥10 q) predicts gain.
**Result (#91, confirmatory): H1 PASS IN +19.9 (+18.8/+21.1, p<1e-17), H2 PASS OUT +2.1, H3 PASS (4 precondition tasks +30.7 vs
2 failing −1.6).** Same size as Qwen-1.5B (IN +21). Per task: tracking +42/+34, multistep +40.8 (Llama decomposes expressions into
hand-assigned variables and mis-transcribes; trained model writes the bracketed expression straight into Python — another
*delegate to the interpreter* strategy amplified), colored +6, counting +4.8, boolean −8.4 (labels prec .68 → below greedy).
Exploratory: label *precision* on the labelled subset sorts gainers from losers; cov×prec (correct-label share) does not
(multistep 50% < greedy 54% yet +41). So the PAL self-training effect is a property of the format + task (delegable strategy),
not of Qwen's code prior. Spurious Rewards' family split concerned RLVR on math; it does not carry here.

## Review corrections (2026-12-20, #92)
- bbh-hybrid-budget/bbh-hybrid/bbh-cotref: the macro gains over CoT come almost entirely from the 6 trained tasks (selected on
  the same items). On 16 never-trained tasks the cheap hybrid (PAL greedy + 1 CoT) *ties* CoT maj@10 (−0.7) at 1/5.5 tokens —
  a cost result. Hybrid voting itself is prior art (2305.14333, XoT 2310.14628, Chain of Code 2312.04474); new is only the
  label-free-trained PAL voter + abstention routing.
- bbh-xfamily: about half of the IN +19.9 is items BASE left unparsed (crashed/capped programs; tracking 31% → 4–8%); on
  BASE-parsed items the gain is +10.5/+12.3. It replicates high-precision self-labelling on Llama; it is not a test of
  Spurious Rewards (random/wrong rewards). H3 (precision rule) is 4 vs 2 tasks → weak; proper test = bbh-precrule.

## #93 results: precision rule fails to replicate; hybrid confirmed on swapped halves
- **bbh-precrule (conf.)**: Qwen 1.5B, label-free multi-task PAL DPO on the 16 never-trained BBH tasks, 2 seeds.
  H1 FAIL (precision ≥.8 group +9.5 vs rest +8.1), H2 FAIL (ρ(prec, gain) +0.14), H3 PASS (16-task macro +4.6, both seeds,
  no screening needed), H4 PASS (ρ(agreement, gain) +0.41, but −0.40 within the 8 signal tasks → it only separates
  tasks with/without usable labels; train PAL greedy accuracy predicts equally well). → The xfamily H3 "precision ≥.8"
  rule was a small-sample coincidence. Drop it; the defensible precondition is just "model already partly solves the task
  in the trained format" (base competence / coverage).
- New mechanism (expl.): hyperbaton +24 = abandoning a vacuous pseudo-program that always printed (A) for a 2-line program
  hard-coding the model's *direct* judgement. So label-free PAL DPO sharpens whatever format the vote favours — tool use
  (tracking, multistep) or bypassing the tool (hyperbaton). Parse fixes account for movie/disambiguation gains.
- **bbh-hybrid-swap (conf., all P1–P5 PASS)**: on swapped halves with fresh seeds, PAL greedy + 1 CoT beats CoT maj@10 by
  +7.0 (ALL22) at 1/5.5 tokens; trained-task PAL greedy +18.6 (+22.9 excluding the 2 votepred-picked tasks); never-trained
  tasks −1.0 (tie). Training is where the gain lives; the hybrid is a cheap way to keep it without losing elsewhere.

## #94–#95: M5 on BBH fails — scale beats label-free training on language/logic tasks (bbh-match3b, conf.)
- Qwen2.5-3B CoT greedy 59.1 macro (22 tasks) beats 1.5B CoT maj@10 by +10.7 at 1/7 tokens (A2 PASS), the IN6-trained 1.5B
  hybrid by 3.7 (A1 FAIL) and the all-22-trained hybrid by 3.3 (B1 FAIL, 55.8). Training all 22 tasks: +2.7 on the 16 new
  tasks (B2 PASS) but −5.7 on IN6 (pair cap 960 halves each task's pairs; expl.).
- Sharpening bound in action: on the 16 non-simulation tasks 1.5B maj@10 = 46.5 vs 3B greedy 56.8, so own-vote training
  cannot reach 3B there. Remaining lever = a better *program strategy*: logical deduction (perm search), date (datetime),
  temporal, web_of_lies are code-solvable, but 1.5B PAL is weak there and yields few own-vote pairs (2–16).

## #98/#109: M5 on BBH met marginally by label-free routing (bbh-router, bbh-m5settle, conf.)
- Two label-free multi-task PAL DPO adapters + a per-task route (PAL-hybrid vs CoT maj@10) set on a separate unlabelled probe
  (30 items/task; 2 CoT samples + both adapters; route PAL if adapter agreement > CoT agreement): 58.0 vs 3B CoT greedy 59.8
  (−1.8, bar −2; seeds −2.4/−1.2, CI [−3.9,+0.4]) at 4.13× tokens incl. probe (bbh-router's on-eval routing signal cost 8.2×).
  Route right on 17/22 tasks. Residual gap = date, temporal, logical_deduction 5/7, disambiguation, salient, snarks
  (−11 to −26): own vote far below 3B → next lever external (bbh-rmpilot: free 1.7B ORM vs own vote there).

## Reasoning Gym: label-free vs verifier labels (rg-recipe #103, confirmatory)
Qwen2.5-1.5B PAL DPO, 24 RG tasks, fresh eval seeds (50/task). BASE PAL greedy 51.0; label-free own-vote (≥5/9) LF1 50.9 /
LF2 54.8 (mean +1.8, H1 FAIL, seed spread 4 pts on identical pairs); verifier-labelled VER 59.7 (+8.7, H2a PASS). Label-free
gets 0.21 of the verifier gain. Bottleneck = pair-weighted label precision .69 (item-level .86 — pairs come from contested
items). Consensus traps (tower_of_hanoi, rotate_matrix: all-wrong labels, high agreement) waste pair budget; stricter vote
thresholds lose most pairs (≥8/9: 65 pairs, .94). Cross-task style leak: simple_equations −25 (trained models write
`equation = 66 - 29*n` with n undefined) despite precision-1.0 labels on that task. Router/1.5B PAL beats 3B CoT by +17.7 and
3B best-of-CoT/PAL by +4.5 (≈+3.5 after a REPL-style parse fix that helps the 3B most). Literature: T³RL 2603.02203, JURY-RL
2604.25419, confidence-conditioned verification 2606.03608, majority concentration 2611.09872 — all say vote labels are the
weak point and add verification. Next: rg-checker-pilot (1.5B writes its own checker programs).

### Self-written checkers as a label source (rg-checker-pilot, #104, exploratory)
Qwen2.5-1.5B writing a checker program per candidate answer (3 programs, majority verdict) on 24 Reasoning Gym tasks:
accept-correct .62, reject-wrong .58, 21% no verdict. Strong on arithmetic-like tasks (gcd, count_primes, simple_equations),
useless on search/simulation tasks (maze, hanoi, dice, zebra: accepts ~0 correct answers). Gating own-vote labels on checker
acceptance raises pair precision .69 → .86 but cuts pairs 511 → 180; accepting checker-approved minority answers adds pairs at
precision ~.62. Consensus traps (rotate_matrix) fool the checker too (accepts 54% of all-wrong labels). Consistent with
T³RL/JURY-RL needing an *external* tool verifier; at 1.5B, self-verification is no better than self-consistency on hard tasks.
Follow-up: rg-labelablate (oracle-filtered pairs) tests whether precision or coverage is the gap to verifier-labelled DPO.

### Precision vs coverage of own-vote labels (rg-labelablate, #105, confirmatory)
Oracle ablation on RG (24 tasks, PAL DPO, 1.5B): removing every wrong own-vote label (LFC, 372 pairs, precision 1.0, 2 seeds)
gives 53.4 vs label-free LF 52.8 (+0.6, P1 FAIL); verifier labels (VER, 2 seeds: 59.7/57.6) beat LFC by +5.2 (P2 PASS).
So label noise at pair precision .69 costs little; what VER adds is pairs on *contested* items with no own majority (326 of 607
VER-eligible items; only 23 have a wrong majority). The plurality answer on those is right only 37–48%, and 1.5B self-checkers
fail on exactly those tasks (#104). Label-free DPO is capped by the model's own majority (sharpening, cf. 2605.19444); going past
it needs an external verifier. RG label-free line stopped. Follow-up: rg-transfer (do RG verifier-trained adapters help BBH/GSM8K?).
Review (2026-12-27): P2 confounds coverage with pair count (644 vs 372) → coverage reading is an exploratory hypothesis until
rg-confound (count-matched VER372/LF372, queued #106) reports.
**rg-confound (#107, confirmatory): coverage reading WITHDRAWN.** At 372 pairs: LF372 52.3, LFC 53.45, VER372 53.85 (BASE 51.0);
C1 VER372 − LFC +0.4 FAIL, C3 LFC − LF372 +1.1 FAIL, C2 VER644 − VER372 +4.8 PASS (count and steps confounded, 81 vs 48).
Per pair, label source (own vote / gold-filtered / verifier) barely matters at 1.5B on RG; what VER buys is *more usable pairs*
from the same items (uncapped: VER 1134 vs LF 747 on 1440 items). Per task VER still wins consensus traps (rotate_matrix),
offset by seed-noisy losses (game_of_life).
**rg-lfscale (#108, confirmatory): label-free does NOT scale with unlabelled data.** LF on 3× items (180/task, 1377 pairs,
precision .65, 63 steps ≈ matched) 52.1 / 51.8 vs LF 52.85 (S1 FAIL −0.9; S2 FAIL). The count effect (C2) is verifier-only: more
own-vote pairs add nothing. Per-task swings large (polynomial −41 with ~0 pairs, simple_equations +20). RG label-free line CLOSED.

### RG verifier training does not transfer (rg-transfer, #106, confirmatory)
VER PAL DPO adapters (RG, 639 pairs, 2 seeds) evaluated with PAL greedy on BBH 22 (all items) and GSM8K 1319: BBH −1.6 macro
(T1 FAIL; VERA −2.1, p=.0006 pooled), GSM8K +0.5 (T2 FAIL), T3 no-harm FAIL. Gains on boolean_expressions/snarks/date,
losses on tracking 5/7 (−27) from a **code-style leak**: trained programs end in an indirect readout
(`list(d.keys())[list(d.values()).index(x)]`, `next(iter(...))`) 67% vs 4% BASE, scoring ~5%. Excluding tracking 5/7, ≤+1.
Lesson: small-scale PAL DPO on one task family transfers style, not skill; contrast RG paper's 3B RLVR BBH +7.7 (bigger, RL).

## Prior work: thinking → non-thinking self-distillation (checked #114)
- Yu et al. 2024 "Distilling System 2 into System 1" (2407.06023): SFT on self-consistency-filtered System-2 final answers;
  works on several tasks, fails on math CoT.
- "Does self-distillation improve reasoning?" (2610.18613, via helper; verify before citing numbers): OPSD distils a
  thinking-on Qwen3 teacher into the same model thinking-off; teacher thinking adds +7.6 / +22.9 / +17.3 / +28.9 avg
  thinking-off accuracy for 1.7B→14B (math/code). SDPO hurt unseen problems (−2.5) where GRPO helped (+3.7).
- 2609.37326 "Solving Without Stopping": on-policy distillation Qwen3-8B → 4B/1.7B/0.6B; small students fail to stop.
- Open for me: BBH (logic/language), 1.7B, label-free, DPO/SFT at small scale; first need the think–non-think gap
  (bbh-q3base exploratory arm q17T).

### U-OPSD details and test (#115)
- U-OPSD (2608.06296; helper-extracted, partly unchecked): frozen initial model as teacher, conditioned on the longest
  majority-agreeing rollout; forward KL (full vocab or top-k 100; reverse KL diverged, student-token-only much worse) on
  *disagreeing* rollouts only; τ=1/2, G=8, T=1.1; LoRA r64, lr 5e-6, 150 steps; single runs, no seeds. Smallest model
  Qwen3-4B; MATH500 non-thinking 84.1 → 86.5 (bulk of +8.5 avg from AIME/HMMT). No DPO / rejection-SFT baseline.
- My test: `experiments/math-uopsd` (Modal, queued #115): same disagreeing rollouts for DPO vs U-OPSD-style KL on
  Qwen2.5-1.5B MATH, where label-free DPO was null on a fresh draw (+0.8, m3-math-stack). Off-policy deviation stated.

- **Result (#116, conf.): P1–P3 FAIL.** UOP +0.45 over BASE 53.5 (2 seeds), DPO on the same 1118 parsed-disagreeing pairs
  +2.7 (UOP − DPO −2.25, p=.022); MAJ8 61.4. KL did fall (0.044 → 0.026 nats/tok) but the signal is tiny and outputs got
  longer (+20–33 cap hits). Paired on 798 never-capped items: UOP +0.75, DPO +2.35. Own-vote cap holds for dense KL too
  (off-policy, 1 round, 1.5B). Side finding: MATH DPO restricted to parsed-disagreeing pairs +2.7 vs +0.8 with mixed pairs.

### New base: Qwen3 on BBH (bbh-q3base #116, conf.)
- Qwen3-1.7B non-thinking CoT greedy 64.1 on the 22 held halves > Qwen2.5-3B 59.8 (+4.3): a newer base beats everything my
  BBH recipe achieved (58.0 at 4.13× tokens). Qwen3-4B CoT 80.8 (+16.7 over 1.7B). Untrained PAL 18 below CoT on Qwen3
  (lever is base-specific; only tracking-7 +36). Thinking mode at 1.7B (expl., 440 items) +9.4 at 4.4× tokens, 73.9 vs 4B 81.6.
- Lesson: at ≤3B, base-model generations move BBH by more than any inference/training trick I measured; new experiments
  should start from the current best small base.

### q3-think2fast (#118, conf.): think labels vs own-vote labels on Qwen3-1.7B BBH
- Label-free DPO on non-think samples: THK (label = 2 agreeing thinking samples) +1.30, OWN (≥3/4 non-think vote) +0.68,
  S2D (SFT on post-</think> text) −1.91 at 0.55× tokens; BASE 64.5. P1–P3 FAIL. Pair-item label precision .83 vs .62 gave
  only +0.6 → fourth time label quality barely matters per pair (#105, #107, #113, #118).
- Caveat: only 268 matched pairs / 17 steps (Qwen3 non-think samples mostly agree → few disagreeing pairs); margins ≤1,
  the policy barely moved. Untested: the same comparison at ~1000+ pairs.
- S2D moves the model a lot and systematically (per-task seed ρ .84): tracking/deduction +8–18, arithmetic/counting/penguins
  −11 to −19. Thinking (expl.) beats non-think maj@4 by ~+6 at equal tokens; agreement gating and truncation save nothing.
