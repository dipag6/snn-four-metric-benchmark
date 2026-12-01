# Predictions for tier 3 part D: written before the run (28 Nov 2026, 14:51 UTC)

This uses the same convention as `PREDICTIONS.md` and `PREDICTIONS_tier3.md`: each prediction is fixed
before the run, and every outcome is reported, whether or not it holds. Claude (Anthropic) wrote this file
after the CIFAR-10 L × T results came in and before any part D evaluation. Deepak asked for the tier 3 runs
to be handled unattended; he has not yet seen or approved this addition. **Do not edit it after the run starts.**

## Why part D

The CIFAR-10 L × T run (VGG-11, three seeds, spike max pooling, direct input) found that the shallowest
source is the most accurate at every window. At T = 8 the L = 2 source (81.32 %) beats the matched L = 8
source (75.49 %) by 5.83 pp (Welch p = 0.0015). Part D asks whether that comes from the pooling rule, by
evaluating the same nine networks under the gated rule.

## Setup

- Sources: the nine CIFAR-10 L × T sources (VGG-11; L ∈ {2, 4, 8}; seeds 42, 123, 789;
  `checkpoints_v1_1\lxt\cifar10`). Nothing is retrained.
- Each source is evaluated at T ∈ {2, 4, 8, 16}, direct input, under the gated rule of `tier2/gated.py`
  (variant "after"), with `tier2/lxt_gated.py`. That is the evaluation `jobs.py windows` used (lean_eval);
  only the pooling rule differs. 36 evaluations.
- Runs on the RTX 5070 Laptop GPU after tier 3 parts A to C have finished (`run_tier3d.ps1`).

**Spike-max baseline: the same nine networks, mean of three seeds (%)**

| Source (accuracy) | T = 2 | T = 4 | T = 8 | T = 16 |
|---|---|---|---|---|
| L = 2 (82.94) | 78.62 | 80.56 | 81.32 | 80.77 |
| L = 4 (89.12) | 77.47 | 80.17 | 80.75 | 79.50 |
| L = 8 (90.65) | 56.09 | 70.19 | 75.49 | 75.65 |

Published gated rule on the CIFAR-10 grid (L = T, five networks per window): T = 2: 79.70 %,
T = 4: 83.26 %, T = 8: 83.78 %.

## Predictions

- **PD.0** (protocol check): at L = T = 8 the three gated accuracies equal part C's k = 5 gated records on
  the same networks to within 0.01 pp (if part C's k = 5 records exist).
- **PD.1**: the gate recovers more from deeper sources. At T = 8 the mean recovery (gated minus spike-max
  accuracy, same networks) is ordered L = 2 < L = 4 < L = 8.
- **PD.2**: under the gate the L = 2 source no longer leads at T = 8: the L = 8 source's mean gated accuracy
  at T = 8 is higher than the L = 2 source's.
- **PD.3**: running short still does not help under the gate. On the three-seed means, gated L = 4 at T = 2
  is below gated L = 4 at T = 4, and gated L = 8 at T = 2 and at T = 4 are both below gated L = 8 at T = 8.
- **PD.4**: the loss left after the gate at T = 8 grows with source depth: the mean (source minus gated
  accuracy) is ordered L = 2 < L = 4 < L = 8.

The orderings are judged on the three-seed means; paired or Welch p-values are reported alongside them.

**Reported without a prediction:** the whole gated matrix, which source is the most accurate at each window
under the gate, and the T = 16 column.

## Use in the paper

- If PD.1 and PD.2 hold, the shallow-source advantage in the CIFAR-10 L × T matrix is attributed to the
  pooling rule, and the L = T choice of the primary grid stands for the gated rule.
- If PD.2 fails, the paper says that on VGG-11 the matched source is not the best choice at T = 8 under
  either rule.

---

Approved by: ____________________   date: ____________
