# Predictions for the tier 3 runs: written before any run (28 Nov 2026, 09:18 UTC)

This uses the same convention as `PREDICTIONS.md`: each prediction is fixed before its run, and every
outcome is reported, whether or not it holds. Claude (Anthropic) wrote this file at Deepak's request on
28 Nov 2026; the authors have not yet approved or dated it. **Do not edit it after the runs start.**

All runs are on the RTX 5070 Laptop GPU and start after the CIFAR-10 L × T run has finished.

---

## A. Fashion-MNIST L × T with ten more seeds

**Setup**
- QCFS sources on Fashion-MNIST at L ∈ {2, 4, 8}, with seeds {7, 21, 99, 202, 314, 555, 1001, 2024, 2718, 3141}.
- Training follows the five-seed grid exactly: `jobs.py qcfs-train`, i.e. run.py, 64 epochs, batch 256.
- Each source is evaluated at T ∈ {2, 4, 8} under both codes (`jobs.py windows`).
- The results are pooled with the five-seed matrix (`results_v1_1/lxt_cpu/fmnist`), giving 15 seeds per cell.

**Five-seed baseline, direct coding (%)**

| | T = 2 | T = 4 | T = 8 |
|---|---|---|---|
| L = 2 | 89.53 | 89.90 | 87.76 |
| L = 4 | 82.70 | 89.17 | 90.29 |
| L = 8 | 72.83 | 83.94 | 89.37 |

**Predictions**
- **PA.0** (protocol check): on each diagonal cell, the ten-seed direct-coded mean lies within 1 pp of the five-seed mean.
- **PA.1**: over 15 seeds, the L = 4 source is more accurate at T = 8 than at T = 4 (paired t-test over the 15 networks, two-sided p < 0.05).
- **PA.2**: over 15 seeds, the L = 2 source is more accurate at T = 4 than at T = 2 (paired, p < 0.05).
- **PA.3**: no source is more accurate at a window shorter than its depth. On the 15-seed means, L = 4 at T = 2 is below L = 4 at T = 4, and L = 8 at T = 2 and at T = 4 are both below L = 8 at T = 8.
- **PA.4**: at T = 8, the L = 4 source is more accurate than the L = 8 source (Welch, p < 0.05).

**Use in the paper**
- If PA.1 and PA.2 hold, Section 4 states the Fashion-MNIST exception as established.
- If either fails, the paper says that one-step advantage was not confirmed with 15 seeds.

## B. CIFAR-100: the five lost sources retrained

**Setup**
- QCFS sources at L = T = 8 (s789), 4 (s42, s123, s789) and 2 (s789) are retrained with `jobs.py cifar-train`, using the grid's protocol (120 epochs).
- Both pooling rules are then applied (`jobs.py gated-eval`).
- The results are pooled with the four surviving networks (`results_v1_1/cifar100_l4_gated`), giving three networks at each T.

**Published three-seed baseline**

| | T = 2 | T = 4 | T = 8 |
|---|---|---|---|
| Source (%) | 51.11 | 59.25 | 64.30 |
| Spike-max conversion (%) | 47.83 | 48.37 | 39.76 |

Direct training at T = 16: 52.14 ± 0.36 %.

**Predictions**
- **PB.0** (protocol check): each retrained source lies within 1.5 pp of the published source mean at its L.
- **PB.1**: the gate improves direct-coded accuracy on all nine networks.
- **PB.2**: the mean gain grows with T: T = 2 < T = 4 < T = 8.
- **PB.3**: the CIFAR-10 reversal does not replicate. Neither gated row (T = 4 or T = 8, three networks each) beats direct training at T = 16 by a Welch-significant margin (p < 0.05).

## C. Pooling-stage dose test on VGG-11 / CIFAR-10

**Setup**
- VGG-11 is modified so that the deepest k of its five pooling stages use max pooling and the rest use average pooling (`tier2/poolmix.py`), for k ∈ {0, 1, 3, 5}. The architecture, parameters and spatial sizes are otherwise identical.
- QCFS sources are trained at L = T = 8 with seeds 42, 123 and 789.
- For k ∈ {0, 1, 3}, sources are trained with the grid's protocol (120 epochs; `jobs.py poolmix`).
- k = 5 is the standard VGG-11. Its sources are the L = 8 sources of the CIFAR-10 L × T run.
- Each source is converted at T = 8 with direct input, under spike max pooling and under the gated rule. At k = 0 the two rules coincide by construction.

**Predictions**
- **PC.1**: the spike-max conversion loss rises monotonically with k (cell means: k0 < k1 < k3 < k5), and the k = 5 loss exceeds the k = 0 loss by more than 5 pp.
- **PC.2**: the gate's recovery (gated minus spike-max accuracy) rises monotonically with k, from zero at k = 0.
- **PC.3**: the loss remaining after the gate varies across k by less than half as much as the spike-max loss does (range over the four cell means).
- **PC.4**: source accuracy changes across k by less than 2 pp (range of cell means), so k does not change the task the converted network faces.

If PC.1 or PC.2 fails, the paper's dose reading (Section 7.3) is weakened accordingly, and the paper says so.

---

Approved by: ____________________   date: ____________
