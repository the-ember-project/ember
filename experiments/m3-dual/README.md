# m3-dual: label-free DPO on both formats (CoT + PAL) — does the vote itself improve?

**Why (from m3-iter-stop, #57).** Label-free MIXR-DPO trains only the CoT format toward the model's own CoT+PAL vote.
Round 1 lifts CoT samples +5.7 but PAL samples only +1.6 (train split), so the vote rises less than the policy;
round 2 then has little left to learn (M6 failed: R2p − R1p = −0.08). Training gains also shrink under mix7 (M5),
where 5 of 7 voters are PAL. If PAL programs are trained toward the vote too (chosen = program whose executed
answer equals the vote; rejected = other programs), the vote — the label source and the M5 inference method —
should improve. Prior work: Multi-Method Self-Training (Chen et al. 2307.10633: text↔code self-training, 176B,
SFT); ScPO (2411.04109, single format); Code Consistency PO (2609.19002). New here: DPO on both formats with one
cross-format vote label, 1.5B, label-free checkpoint stopping, judged under mix7 on the full test.

**Design (Modal L4, one job, `run.py 230`).** Qwen2.5-1.5B-Instruct. gen0 on all 7473 train q (8 CoT + 5 PAL, seed 4051;
last 500 q = label-free monitor, never in pairs). Same pairs seed (7301) for both arms.
- **C** (control): CoT-only MIXR pairs (cap 4370), ckpt every 20 steps to 160; Rule A pick on CoT monitor agreement.
- **D** (dual): the same CoT pairs + PAL pairs (cap 4370), shuffled together, ckpt every 20 to 240; pick by the mean
  of CoT- and PAL-greedy agreement with the own vote on the monitor.
- Test (full GSM8K test, n=1319): greedy CoT, mix7 (2 CoT + 5 PAL, T=0.7), greedy PAL (executed) for BASE, Cp, Dp.

## Prediction (written #57, before any run)
Paired sign tests on the 1319 test q. Cap hit = CoT ntok ≥ 510.
- **V (validity):** BASE greedy CoT 68–72; every arm's greedy CoT parse ≥ 99%; mix7 PAL exec rate ≥ 85% for each arm.
- **D1 (PAL learns):** greedy PAL Dp − BASE ≥ +4, p < .05. Predicted PASS (~70%).
- **D2 (decisive):** mix7(Dp) − mix7(Cp) ≥ +1.5. Predicted ~50%; point guess +1.5.
- **D3 (no CoT cost):** greedy CoT Dp ≥ Cp − 1.0. Predicted PASS (~70%).
- **D4:** Dp greedy CoT cap hits ≤ 60. Predicted PASS.
- **D5 (M5 check, one seed only):** mix7(Dp) ≥ 83.2. Predicted FAIL (~15%). M5 itself needs ≥2 seeds.
- Exploratory: greedy PAL of Cp (does CoT-only training transfer to PAL?), monitor trajectories and picks,
  PAL pair stats (chosen vs rejected length — check no surface feature separates them), mix7 tokens per q.

## Run
CPU smoke (0.5B, HF, SMOKE_ONLY) before queuing. **Back →** `python experiments/m3-dual/analyze.py`.

## Results (Modal L4, 166 min, $3.26; confirmatory, analysed #58)
Full GSM8K test, n=1319. Picks (Rule A): C → s80 (monitor 0.934), D → s60 (mean CoT+PAL 0.921); margins at pick 2.2 / 5.4.

| arm | greedy CoT | cap hits | greedy PAL (exec) | mix7 | mix7 PAL exec | mix7 tok/q |
|---|---|---|---|---|---|---|
| BASE | 69.45 | 15 | 64.59 (94.6%) | 76.42 | 0.897 | 1124 |
| Cp (C_s80) | 74.53 | 13 | 64.97 (90.3%) | **81.43** | 0.858 | 1156 |
| Dp (D_s60) | 73.62 | 11 | 68.76 (98.9%) | 78.62 | 0.981 | 1138 |

- V: PASS (BASE 69.45; parse 100%; mix7 PAL exec ≥ .85 for all arms, C only just at 0.858).
- **D1 PASS:** greedy PAL Dp − BASE +4.17 (107/52, p=1.5e-5).
- **D2 FAIL (reversed):** mix7 Dp − Cp **−2.81** (59/96, p=0.004). Dual training *hurts* the vote.
- D3 PASS (CoT Dp − Cp −0.91, p=.44). D4 PASS (11 hits). D5 FAIL (78.62 < 83.2), as predicted.
- Exploratory: mix7 Cp − BASE **+5.00** (120/54, p=6e-7): best 1.5B mix7 so far (earlier trained arms +2.5–3.4 under
  mix7, all unstopped or soup). mix7 Dp − BASE +2.20 (p=.03). Cp's greedy PAL barely moves (+0.38).

**Diagnosis (exploratory, from test_mix files):**

| arm | CoT sample acc | PAL sample acc | PAL no-answer | PAL acc given exec | PAL-only vote | 5 PAL unanimous |
|---|---|---|---|---|---|---|
| BASE | .652 | .580 | .103 | .647 | .704 | .312 |
| Cp | .721 | .604 | .143 | .705 | .754 | .328 |
| Dp | .713 | .661 | .019 | .674 | .730 | .485 |

D's PAL samples are individually more accurate but vote worse: (1) the PAL pairs taught "make the program run"
(rejected = any non-vote program, including crashes), so the free abstention filter disappeared: programs that used
to crash on hard questions now print a wrong number (exec-conditioned accuracy is *lower* than C's, .674 vs .705);
(2) PAL samples became more correlated (unanimous 31→49%), so errors agree and outvote correct CoT samples.
Lesson: when training a format whose failures act as abstention in a vote, don't reject non-executing outputs —
or measure the vote, not the per-sample accuracy. The route to M5/M6 is not "train PAL toward the vote" in this form.


## Review 2026-12-06 (session #64): D2 relabelled OVERSTATED
The −2.81 (p=.004) compares Dp with one Cp draw (81.43) that later proved high: four fresh stopped CoT-only seeds scored 79.0–79.9 (m5-stop, m5-vote10). The sign test covers item variation only, not training/sampling seed. Against its own BASE, Dp gained +2.20 under mix7, inside the spread of the four CoT-only seeds (+1.44, +2.28, +2.35, +2.43). Supported reading: dual CoT+PAL training does **not help** the vote; that it **hurts** is not shown. The D2 FAIL verdict as pre-registered stands as measured.
