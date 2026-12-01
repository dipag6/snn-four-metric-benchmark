# Predictions for the tier 2 runs — written before any run, to be approved first

This follows the convention of the thesis. Each prediction is written down before the
run and judged after it, and every outcome is reported, including the ones that
weaken the paper.

**Deepak / Prof. Chowdhury: edit anything you disagree with, then date it below.
Do not change it after the runs start.**

Baselines are the published records in the v1.0 tag.
- Shallow backbone: five seeds, Table 5 of the paper.
- CIFAR-10: Tables 9 and 10.

---

## 0. Gated-pooling re-implementation (done 21 Nov, CPU, before anything else)

The original gated-pooling code was not kept, so it was rewritten in
`tier2/gated.py`. It was then checked against all 45 published direct-coded
MNIST-family gated records. Section 0 of `RESULTS_LOG.md` gives the outcome.

**Prediction for the L4 check tonight.** On the four CIFAR-10 sources that survived
(T = 2 s42; T = 4 s42, s456, s789), the rewritten gate reproduces the published
gated accuracy within 0.15 percentage points on each network.

**If it fails:** no new gated number is used until the discrepancy is explained.

## 1. Average-pooling ablation (job D)

Setup: shallow backbone, QCFS sources trained with average pooling, L = T ∈ {2, 4, 8},
five seeds, three datasets. Same protocol as the grid otherwise.

Published direct-coded loss under spike max pooling (source minus converted, pp):

| | T = 2 | T = 4 | T = 8 | growth, T 2→8 |
|---|---|---|---|---|
| MNIST | 0.42 | 1.09 | 2.26 | +1.84 |
| Fashion-MNIST | 1.92 | 2.85 | 2.83 | +0.91 |
| KMNIST | 1.45 | 2.37 | 3.40 | +1.95 |

- **P1.1** Under average pooling the direct-coded loss grows from T = 2 to T = 8 by less
  than half the growth under spike max pooling on each dataset:
  - MNIST < 0.92 pp
  - Fashion-MNIST < 0.46 pp
  - KMNIST < 0.98 pp
- **P1.2** At T = 8 the average-pooling loss is no larger than the gated-max loss:
  - MNIST 0.64 pp
  - Fashion-MNIST 1.42 pp
  - KMNIST 1.21 pp

**If P1.1 fails** (the loss still grows with the window), something other than the
max operator drives the growth. Section 5's attribution is then weakened, and the paper
says so.

The energy columns of these runs are not comparable (see `tier2/avgpool.py`). Accuracy
only.

## 2. Direct-coded input for direct training (job E)

Setup: STBP at T = 8, five seeds, three datasets, direct input instead of rate input.

Published rate-coded STBP at T = 8:

| | Accuracy (%) |
|---|---|
| MNIST | 99.33 ± 0.08 |
| Fashion-MNIST | 91.12 ± 0.11 |
| KMNIST | 96.76 ± 0.13 |

- **P2.1** Direct input raises direct-training accuracy at T = 8 on all three datasets.
- **P2.2** The rise is largest on Fashion-MNIST, where the rate encoder costs most.

**How it will be used.** The paradigm gap is re-scored at matched timestep and matched
input code:

- STBP-direct T = 8 minus spike-max QCFS-direct L = T = 8;
- STBP-direct T = 8 minus gated QCFS-direct L = T = 8.

The share of the gap removed by the gate is recomputed from those two numbers. If direct
input helps direct training, the share falls, and the paper reports the lower figure
next to the current 39–58 %.

## 3. CIFAR-10, five seeds for direct training (job C)

New runs: STBP at seeds 456 and 1337, T ∈ {4, 8, 16}.

Published three-seed STBP accuracies:

| T | Accuracy (%) |
|---|---|
| 4 | 74.01 ± 0.27 |
| 8 | 77.77 ± 0.38 |
| 16 | 80.60 ± 0.22 |

- **P3.1** Each new seed falls within the published mean ± 1 pp.
- **P3.2** With five seeds a side, gated conversion at T = 8 still exceeds direct
  training at T = 16. The current gap is +3.32 pp, with four seeds against three.

## 4. CIFAR-10, the two lost conversion sources (job A, then B)

New runs: QCFS sources at L = T = 2 seed 789 and L = T = 8 seed 1337. Each is evaluated
under both pooling rules on the same network.

- **P4.1** The gated rule improves direct-coded accuracy on both networks.
- **P4.2** The improvement is larger at T = 8 than at T = 2.

These are new trainings at old seeds, so their numbers will not equal the original
seeds' records. They are labelled as retrained.

## 5. CIFAR-100, gated rule on the surviving sources (job B)

Sources: T = 2 at seeds 42, 123 and 789; T = 8 at seeds 42 and 123. Evaluated under both
rules, paired.

- **P5.1** The gated rule improves accuracy on every network.
- **P5.2** The mean gain at T = 8 exceeds the mean gain at T = 2.

## 6. Longer windows (run on CPU here, inference only)

Setup: the L = 8 sources at T ∈ {16, 32, 64}, both codes, five seeds, records saved.

- **P6.1** These regenerate the Section 6.2 figures within 0.3 pp: 97.4 % direct-coded on
  MNIST at the longest window, and 63.5 % → 79.0 % rate-coded on Fashion-MNIST.
- **If they differ**, the paper takes the regenerated values, which now have records.

---

Approved by: ____________________   date: ____________
