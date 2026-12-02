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
