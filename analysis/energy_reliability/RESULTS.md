# Results of the energy-reliability analysis (run 19 Dec 2026, after the plan of 09:15 UTC)

Script `reliability.py`, loader `load.py`, output `output/reliability.out` and `output/reliability.json` (all in `analysis/energy_reliability/`).
Data: repository tag v1.1, 1,285 per-run records (the invalid first A100 run is excluded; it is not in the v1.1 tree), 1,144 spiking
records used for energy, 242 configurations with at least three networks.

**Loader check passed before any new quantity was computed:** ICETE 2685 Table II (every N_SOP and
energy) and Table III (every crossover and top-layer rate) were reproduced exactly.

## Predictions

| | Prediction | Outcome |
|---|---|---|
| P1 | Seed 95 % CI half-width of E*_AC < 5 % (STBP T = 4, every dataset) | **Failed.** MNIST 11.2 %, Fashion-MNIST 9.8 %, N-MNIST 34.8 %; KMNIST 3.6 %, CIFAR-10 3.1 %, CIFAR-100 1.9 % |
| P2 | T4 platform within 3 % of RTX 5070 (MNIST STBP T = 4) | **Held.** 1.122 vs 1.133 pJ (-1.0 %); A100 1.129. Not blind: see D2 |
| P3 | Split G1 verdicts only where the mean margin is below 10 % | **Failed.** Two splits at 1.89 pJ with margins near -27 % (Fashion-MNIST L4 T8 direct, both grids). The rate condition never split there; the direct-coding energy condition did |
| P4 | Three-seed screen disagrees > 20 % near the limit, < 5 % when SD < 0.5 pp | **Held.** Of the three cells within 0.3 pp of the limit, two disagree 59 % (SD 1.18) and 46 % (SD 1.25), the third 3 % (SD 0.72); both cells with SD < 0.5 pp 0 % |
| P5 | Operation-count bound > seed CI half-width (MNIST STBP T = 4) | **Failed.** 8.5 % vs 11.2 % |
| P6 | Constant > operation count > seed and platform, every dataset | **Failed.** Constant first everywhere; then seed on MNIST, Fashion-MNIST and N-MNIST, operation count on KMNIST and CIFAR |

## Main findings

1. **Where verdicts are decided (Q6).** Of 242 configurations: 124 have the 8-bit network cheaper at both
   published constants, 98 have at least one network that is never cheaper (direct-coded MAC residue),
   20 lie inside the 0.9-1.89 pJ bracket, none is cheaper at both. Seeds straddle a published constant
   in 2 configurations (KMNIST QCFS L2 T2 rate, at 0.9 pJ).
2. **Seed (Q1).** Median CV of E*_AC across networks 3.3 % (max 14 %). Three seeds leave MNIST at
   1.133 pJ +- 0.127 (95 % CI), five seeds 1.122 +- 0.059. Per seed (42, 123, 789): 1.189, 1.089, 1.121;
   seed 42 is highest and seed 123 lowest on all three GPUs.
3. **Membrane-state boundary (exploratory E2).** At 0.9 pJ: 0.979 pJ at the mean, 1.163 / 0.831 / 0.944
   for seeds 42 / 123 / 789 (CV 17 %); at 1.1 pJ: 0.134 at the mean, 0.359 / -0.048 / 0.091 (seed 123
   leaves no allowance).
4. **Platform (Q2).** RTX 5070, A100, T4: mean N_SOP within 3.7 %, crossover within 1 % (STBP T = 4),
   no G1 or energy-sign verdict differs between platforms in any of nine configurations.
5. **Operation count (Q5).** Average fan-out over-states SOPs by 8.3-8.7 % on the 28 x 28 CNN, 6.1-6.2 %
   on N-MNIST, 27-30 % on VGG-11 (exact part from the 2 x 2 layers alone: about 6 %). Corrected,
   the CIFAR-10 STBP T = 4 crossover moves 0.734 -> 0.930 pJ (0.779 from the 2 x 2 layers alone),
   which flips its verdict at 0.9 pJ. Exploratory: if the baseline also skips padded MACs, it moves
   to 0.696 pJ instead (-5 %).
6. **G1 (Q3).** At 0.9 pJ: 235 unanimous pass, 6 unanimous fail, 1 split (CIFAR-10 QCFS L2 T16 rate,
   margins +3.4 / -0.7 / +2.0 %). At 1.89 pJ: 210, 29, 3 splits, all direct-coded and all decided by the
   energy condition (E_SNN / E_ANN,fp32 between 0.95 and 1.04). Exploratory E5: measured on whichever
   condition decides, no split lies more than 5 % from its threshold; within 5 %, 1 of 1 (0.9 pJ) and
   3 of 6 (1.89 pJ) configurations split.
7. **G2 (Q4).** Three seeds: coin flip at sigma = 1.20 pp (1.32 pp with five-seed escalation); at
   sigma = 0.8 pp a stable configuration fails 21 % of the time (11 % with escalation). Fifteen-network
   cells: disagreement 59 % (SD 1.18), 46 % (SD 1.25), 52 % (SD 2.02: two outlying networks at 72.96 and
   74.02 % against 67.06-69.54 % for the other thirteen); 14.9 % averaged over the 18 cells.
8. **Residue precision (exploratory E4).** Charging direct coding's first-layer MACs at the 8-bit cost
   instead of 4.6 pJ gives 97 of the 98 never-cheaper configurations a crossover (77 below 0.9, 16
   inside the bracket, 4 above 1.89).

## Deviations from the plan

- **D1.** The first run grouped the dose-test networks across pooling patterns (a loader bug) and
  produced spurious G1 splits. The loader now keys them by pattern. The dose-test records with average
  pooling (18) and the average-pooling sources (90) carry `energy_comparable: false` in the record
  itself, because average pooling makes later layers run MACs; they are left out of every energy
  question. They are not outliers and no other record was removed.
- **D2.** During loader validation the T4 grid's crossover (1.1203, at the mean N_SOP) was printed
  before the analysis ran, so P2 was not blind when scored.
- **D3.** Q5 adds two exploratory variants: the 2 x 2 layers alone (exact) and a baseline that also
  skips padded MACs.
- **D4.** Q7's "share of E*_AC" is computed as the relative range each source spans (upper / lower - 1).
- **D5.** E2 (membrane-state boundary per seed), E4 (residue precision) and E5 (G1 margin on the
  deciding condition) are exploratory.
- **D6.** Two v1.1 folders whose records do not name their dataset (`stbp_direct/*`,
  `fmnist_rtx5070_extra_sources/fmnist`) were first labelled MNIST by a fallback; they are now labelled
  from their path. Their configurations were already separate, so no statistic changed; only the
  per-dataset split of Q6 did.

- **D7 (added after reading the submitted thesis, 19 Dec).** The plan listed the T4 copy of the MNIST
  grid as "not analysed before". That was wrong: thesis Section 4.8 and Table F.13 had already compared it
  with the primary grid (accuracy within 0.53 points, spike rates within 1.3 %, calibrated energies within
  2.4 %, all nine G1 verdicts identical). P2 was therefore not blind in a second sense. The thesis had also
  reported the A100 agreement (rates within 2.2 %, energies within 3.2 %, all 27 G1 evaluations), the
  three-seed interval for a standard deviation (0.52 to 6.3 times the estimate), the measured-int8
  crossover (1.132 -> 0.905 pJ) and the hook fault caught by G1 (bound breached in 261 of 531 layer
  instances). The manuscript lists all of these as earlier results and claims none as new.

## Post-plan analyses (added 19 Dec, after the thesis was read; `post_plan.py`, `output/post_plan.out`)

None of these was in the plan, and the paper labels them post-plan.

- **PP1, baseline cost.** The 8-bit baseline at Horowitz's measured 0.23 pJ per MAC instead of the
  quadratic 0.2875 pJ. Every residue-free crossover scales by 0.8 (a 25.0 % relative range). Network by
  network, MNIST STBP T = 4 at 0.23 pJ: thesis grid 0.951 / 0.871 / 0.897 (seeds 42 / 123 / 789), so at
  0.9 pJ two of three networks are dearer than the 8-bit baseline; five-seed grid 3 of 5 below 0.9; A100
  2 of 3; T4 1 of 3; 8 of 14 MNIST networks in all. N-MNIST 0.790 / 1.011 / 1.026. Over the 242
  configurations, 7 move from inside the bracket to below it, none the other way (inside 20 -> 13).
  The thesis had reported only the mean-based figure (0.905 pJ).
- **PP2, exact bound.** No breach of "ops <= T x dense MACs" in any of the 2,782 layer instances that
  carry a breakdown (largest 0.919 of the bound) or in the totals of the 1,144 records (largest 0.361).

The paper built on these results: `MR604-Journal_Paper2_Energy_Reliability_..._v2.docx` (19 Dec;
v1 superseded).
