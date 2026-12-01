# v1.1: post-thesis experiments for the journal paper

v1.1 adds the code and per-run records of the experiments run after the thesis was submitted, for
the journal paper *Two Mechanisms Behind the Residual Accuracy Loss in ANN-to-SNN Conversion:
Quantisation-Depth Mismatch and Spike-Domain Pooling*. Nothing from v1.0 is changed except the
README and one added line in `requirements.txt` (`scipy`, used only by `tier2/analysis`).

**New**
- `tier2/`: the jobs, the re-implemented gated max-pooling rule (the original implementation was not
  kept), the average-pooling backbone, the drivers used on Colab, the RTX 5070 and the CPU, and
  `analysis/reproduce_tier2.py`, which recomputes every number the paper takes from these records.
- `results_v1_1/`: 844 per-run records:
  - the five-seed L × T matrix on three datasets;
  - sources trained with average pooling;
  - direct training with direct-coded input;
  - five-seed CIFAR-10 direct training and two retrained CIFAR-10 sources;
  - gated pooling on CIFAR-100;
  - longer windows;
  - the checks of the re-implemented gate;
  - ten more Fashion-MNIST sources per depth and their L × T matrix;
  - the five lost CIFAR-100 sources retrained, under both pooling rules;
  - a VGG-11 L × T matrix on CIFAR-10 under both pooling rules;
  - a pooling-stage dose test on VGG-11.
- `tier2/PREDICTIONS.md`, `tier2/PREDICTIONS_tier3.md` and `tier2/PREDICTIONS_tier3D.md`: the predictions
  written before the runs, reproduced unchanged, with `tier2/RESULTS_v1_1.md` giving each outcome. Four
  predictions failed, and that is reported.

**Trained weights (release assets)**
- `MR604_v1.1_weights_mnist_family.zip` (259 networks), `MR604_v1.1_weights_cifar10.zip` (31) and
  `MR604_v1.1_weights_cifar100.zip` (18): the weights of the 308 networks whose final checkpoints could be
  found, from the thesis grids and their A100 and T4 replications to the networks trained for the paper.
  283 were matched to their per-run records by the training history stored in both; the other 25 have no
  history to compare against and are flagged with the weaker check used. `docs/WEIGHTS.md` lists them, and the
  72 networks whose weights were lost. Check downloaded assets with
  `python tier2/weights/check_weights.py <the three zips>`.

**Corrected**
- The v1.0 README said trained weights were assets of a v1.0 release. No such release was published. The
  weights that survive are attached to this release instead, and `docs/WEIGHTS.md` names the 72 networks
  whose weights were lost and the three CIFAR checkpoints that stop short of their final epoch.

**Reproduce:** `pip install scipy`, then run `python tier2/analysis/reproduce_tier2.py` from the
repository root.
