# Tier 2 outcomes (v1.1)

Outcomes of the experiments added for the journal paper, judged against `PREDICTIONS.md`. The
predictions were written on 21 November 2026, before any of these runs, and the file is reproduced here
unchanged; it was not dated or approved by the authors. Every number below is computed from the records
in `results_v1_1/` and `results/` by `analysis/reproduce_tier2.py`. Results are given in percentage points
(pp) unless marked %.

## Verdicts

| Prediction | Outcome |
|---|---|
| P0. The re-implemented gate reproduces the published CIFAR-10 gated records within 0.15 pp | Holds on the two networks that could be tested (≤ 0.01 pp). Two others could not be tested: their archived checkpoints stop before the final epoch. |
| P1.1. Under average pooling the direct-coded loss grows from T = 2 to T = 8 by less than half as much as under spike max pooling | **Holds on all three datasets.** On MNIST the margin is narrow and the T = 8 losses are bimodal across seeds. |
| P1.2. At T = 8 the average-pooling loss is no larger than the gated loss | Holds on Fashion-MNIST and KMNIST; **fails on MNIST** (1.06 against 0.64). |
| P2.1. Direct-coded input raises direct-training accuracy at T = 8 on all three datasets | **Fails.** +1.52 on Fashion-MNIST, 0.00 on MNIST, −0.37 on KMNIST. |
| P2.2. The rise is largest on Fashion-MNIST | Holds. |
| P3.1. Each new CIFAR-10 direct-training seed lies within ±1 pp of the published mean | Holds for all six runs. |
| P3.2. With five networks a side, gated conversion at T = 8 still beats direct training at T = 16 | Holds: +3.15 (Welch 95 % interval 2.16 to 4.13, p = 0.0007; Mann-Whitney p = 0.008). |
| P4.1, P4.2. On the two retrained CIFAR-10 sources the gate helps, and helps more at T = 8 | Both hold: +0.92 at T = 2, +7.81 at T = 8. |
| P5.1, P5.2. On CIFAR-100 the gate helps every network, and more at T = 8 | Both hold on the four networks that could be tested: +0.39 and +0.48 at T = 2, +11.01 and +11.05 at T = 8. |
| P6.1. Longer windows reproduce the thesis figures within 0.3 pp | **Fails as worded.** The five-seed values differ; the paper uses them (MNIST direct T = 64: 97.98 %; Fashion-MNIST rate at T = 16, 32 and 64: 70.91, 75.77 and 79.71 %). |

## Added after the predictions: the L × T matrix on three datasets

This experiment was not in `PREDICTIONS.md`. It re-tests on five seeds and three datasets the claims the
paper had made from a three-seed MNIST matrix (`results/t4_ltsweep`). It uses the 45 sources of the five-seed
grid, so every direct-coded L = T cell equals the grid's own record exactly.

- On MNIST and KMNIST every source does best at the window equal to its depth (the KMNIST L = 8 source ties
  between T = 4 and T = 8).
- On Fashion-MNIST the L = 2 and L = 4 sources do best one step longer: +0.37 pp (paired p = 0.20) and
  +1.11 pp (p = 0.06).
- On every dataset, no source did better at a window shorter than its depth (9 paired comparisons, one tie).
  At a fixed window, no source trained deeper than the window matched the source trained at it (9
  comparisons, losing 0.65 to 16.70 pp).
- The two earlier predictions about the matrix are refuted again. Accuracy rises with L in only 2 of 18
  columns, and the cross-seed spread falls with L in only 3 of 18.

## Records that could not be re-checked

Many CIFAR checkpoints in the project archive were lost to a fault in synchronising it with cloud storage.
An audit on 27 Oct 2026 found 24 of the 48 checkpoints of the published CIFAR grids empty or missing, and three
more stop short of their final epoch: CIFAR-10 `qcfs_T2_s42` (epoch 98) and `qcfs_T4_s456` (113), and CIFAR-100
`qcfs_T2_s789` (52), of 120. No published number is affected, because every record was written when its network
finished training, but those networks cannot be loaded again. That is why only two of the thirteen published
CIFAR-10 gated records (`T4 s42`, `T4 s789`) could be re-checked with the re-implemented gate, and why two CIFAR-10
sources (tier 2) and five CIFAR-100 sources (tier 3, below) were trained again at their original seeds.

## CIFAR-10 L × T on VGG-11 (RTX 5070, three seeds; no prediction file)

Nine sources at L = 2, 4, 8 (seeds 42, 123, 789), converted at T = 2, 4, 8, 16. The run re-tests the claims of
the shallow-backbone matrix, so no predictions were written for it.

- The diagonal equals the training-time records network by network, and reproduces the published grid at the
  same seeds (sources 83.04 / 89.14 / 90.56 % against 83.03 / 88.99 / 90.74 %).
- Running a source short never helped (L4 at T = 2: −2.70 pp; L8 at T = 4 and T = 2: −5.30 and −19.40 pp, every
  network). At a fixed window, a deeper source never matched the matched one.
- The diagonal minimum fails. Under spike max pooling the L = 2 source is the most accurate at every window,
  and at T = 8 it beats the matched L = 8 source by 5.83 pp (Welch p = 0.0015).

## Tier 3 (`PREDICTIONS_tier3.md`, written 28 Nov 2026 09:18 UTC, before the runs)

- **A. Fashion-MNIST, fifteen networks per cell.** PA.0–PA.4 all hold.
  - L4 gains 0.81 pp from T = 4 to T = 8 (paired p = 0.0008).
  - L2 gains 0.41 pp from T = 2 to T = 4 (p = 0.045).
  - At T = 8, L4 beats L8 by 0.71 pp (Welch p = 0.003).
- **B. CIFAR-100, nine networks.** PB.0–PB.3 all hold.
  - The retrained sources lie within 0.51 pp of the published means.
  - The gate improves all nine networks. Its mean gain is +0.42, +4.31 and +11.51 pp at T = 2, 4 and 8.
  - Gated conversion does not beat direct training at T = 16 significantly: +0.93 pp at T = 4 (p = 0.075)
    and −1.74 pp at T = 8.
- **C. Pooling-stage dose test on VGG-11, L = T = 8.** PC.1–PC.4 all hold.
  - The spike-max loss is 4.80, 5.21, 7.11 and 15.07 pp at k = 0, 1, 3 and 5 max-pooling stages.
  - The gate's recovery is 0.00, 0.28, 1.22 and 7.73 pp.
  - The loss left after the gate is 4.80–7.34 pp, and the sources stay within 1.11 pp of each other.

## Tier 3 part D (`PREDICTIONS_tier3D.md`, written 28 Nov 2026 14:51 UTC, before the run)

The gated rule on the nine VGG-11 L × T sources.

- **PD.0 holds:** the results equal the k = 5 records of part C exactly.
- **PD.1 holds:** the recovery at T = 8 is +2.05, +5.90 and +7.73 pp at L = 2, 4 and 8.
- **PD.2 fails.** At T = 8 the gated L8 source (83.22 %) does not beat L2 (83.37 %; p = 0.83).
- **PD.3 holds.**
- **PD.4 holds:** the loss after the gate at T = 8 is −0.43, 2.47 and 7.43 pp.
- **As committed for a PD.2 failure,** the paper reports that the matched source is not the best choice at
  T = 8 on VGG-11 under either rule. Under the gate, L4 at T = 8 reaches 86.65 %, 3.43 pp above the matched
  source (p = 0.018). At T = 16 it reaches 88.13 %, within 1.0 pp of its source.
