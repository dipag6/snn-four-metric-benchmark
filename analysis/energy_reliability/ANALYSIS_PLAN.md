# Analysis plan: how reliable is an SNN energy verdict? (written 19 Dec 2026, 09:15 UTC, before any analysis)

Working title: *How Reliable Is a Spiking Neural Network Energy Claim? Seed, Platform and Constant
Uncertainty in Break-Even Verdicts*

Claude (Anthropic) wrote this plan after Deepak chose the "reliability of verdicts" direction for the
energy journal paper and before any of the quantities below were computed. Deepak has not yet reviewed
it. It follows the convention of `PREDICTIONS.md`: the questions, metrics, decision rules and predictions
are fixed here, and every outcome is reported whether or not it holds. **Do not edit after the analysis
starts**; deviations go in a separate section of the results file.

## What was already known when this plan was written

From the accepted ICETE 2027 paper 2685 (point estimates only): MNIST direct training (STBP) at T = 4
crosses the 8-bit baseline at 1.132 pJ per SOP (RTX 5070) and 1.127 pJ (A100); the membrane-state
boundary is 0.979 pJ at 0.9 pJ per SOP; G1 rejects STBP T = 16 on its hidden FC layer at 1.89 pJ; three
conversion configurations drew opposite three-seed G2 verdicts on the RTX and A100 grids; across those
two platforms accuracy agrees within 0.04 pp, mean spike rates within 2.2 % and energies within 3.2 %;
zero-padding fan-out over-states MNIST SOPs by at most 8.3 %; Table III gives one mean crossover per
dataset. The fifteen-network Fashion-MNIST L x T cell means and SDs were reported for accuracy in the
conversion paper.

**Not analysed for energy before this plan:** the T4 third-platform MNIST grid (30 records), every v1.1
record (CPU and RTX L x T matrices, the fifteen-network Fashion-MNIST cells, the CIFAR-10 L x T and
gated matrices, average-pooling sources, direct-input STBP, five-seed CIFAR-10 STBP, longer windows),
any per-seed dispersion of a crossover constant, any probability that a gate verdict flips.

## Data

Repository tag v1.1 (`results/` and `results_v1_1/`): 1,315 per-run records, almost all with `n_sop`
and per-layer spike rates. `results/quarantined_a100_17aug` is excluded, as in the thesis. Platforms:
RTX 5070 laptop GPU, A100, T4, L4, CPU.

Energy model (unchanged from 2685): E_SNN = N_SOP x E_AC + N_residue x 4.6 pJ (direct-coded first
layer); 8-bit baseline E_q = N_MAC x 4.6 / 16 pJ; crossover E*_AC = (E_q - N_residue x 4.6 pJ) / N_SOP
(no crossover if the numerator is not positive). G1 threshold s* = 4.6 / (E_AC x T), per layer.

**Validation first:** the loader must reproduce 2685 Table II (N_SOP of STBP T = 4: 1,077,410; crossover
1.132 pJ) and Table III before any new quantity is computed. If it does not, stop and find out why.

## Questions and metrics

- **Q1 Seed.** Per-network E*_AC for every configuration (dataset, method, T, L, code, pooling rule)
  with at least three networks: mean, SD, coefficient of variation, 95 % t-interval, range.
- **Q2 Platform.** MNIST grid on RTX 5070, A100 and T4, same seeds: per configuration, the difference
  in mean N_SOP, mean per-layer rates and mean E*_AC between platforms, compared with the across-seed
  SD on one platform. Does any platform change a G1 verdict or the sign of the energy comparison?
- **Q3 G1 stability.** For every configuration with at least three networks, at 0.9 and 1.89 pJ: share
  of networks passing G1, and the margin m = max over layers (s_l / s*) - 1 per network. A verdict is
  *split* when networks of one configuration disagree.
- **Q4 G2 reliability.** (a) Analytic, assuming normal accuracies: a three-seed screen passes with
  probability P = 1 - exp(-1/sigma^2) (sigma in pp), so it is a coin flip at sigma = 1.20 pp; compute
  the curve with the five-seed escalation rule. (b) Empirical: in every cell with fifteen networks
  (Fashion-MNIST L x T, both codes), enumerate all 455 triples and, for triples that escalate, all
  five-network supersets; report the probability that the screen's verdict differs from the verdict on
  all fifteen networks.
- **Q5 Operation count.** Bound the zero-padding fan-out bias for each backbone (shallow CNN, VGG-11
  at 32 x 32) per layer from geometry, weight it by each record's per-layer SOP shares, and express it
  as a one-sided bound on E*_AC.
- **Q6 Constant.** Count configurations whose crossover lies inside the published bracket 0.9-1.89 pJ
  (verdict decided by the constant) versus outside it (verdict independent of the constant).
- **Q7 Budget.** For each dataset's headline configuration (STBP T = 4 against 8-bit), list the size of
  each source as a share of E*_AC: seed (95 % CI half-width), platform (largest between-platform
  difference; MNIST only), operation count (Q5 bound), constant bracket. Rank them.

## Predictions

- **P1.** For STBP at T = 4 on every dataset with at least three seeds, the 95 % CI half-width of
  E*_AC is below 5 % of its mean.
- **P2.** On MNIST, the T4 platform's mean E*_AC for STBP T = 4 lies within 3 % of the RTX 5070 value.
- **P3.** Split G1 verdicts occur only in configurations whose mean margin |m| is below 10 %; every
  configuration with |m| of 10 % or more is unanimous, at both constants.
- **P4.** In the fifteen-network cells, the three-seed screen (with escalation) disagrees with the
  fifteen-network verdict more than 20 % of the time in at least one cell whose fifteen-network SD lies
  within 0.3 pp of the 1 pp limit, and less than 5 % of the time in every cell whose SD is below 0.5 pp.
- **P5.** For the MNIST STBP T = 4 crossover, the operation-count bound (Q5) is larger than the seed
  CI half-width (Q1).
- **P6.** Ranking for every headline configuration: constant bracket > operation count > seed and
  platform.
- **Q6** is reported without a prediction.

## Rules

Configurations with fewer than three networks are listed but not used for Q1, Q3 or Q4. No outlier is
removed. Every number in the paper is produced by `an/reliability.py` from the records and printed in
`an/reliability.out`; anything computed outside the plan is labelled exploratory.
