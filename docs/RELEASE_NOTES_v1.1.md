# v1.1: post-thesis experiments and the energy-reliability analysis

v1.1 adds the code and per-run records of the experiments run after the thesis was submitted, for
the journal paper *Two Mechanisms of Residual Accuracy Loss in ANN-to-SNN Conversion: Quantisation-Depth
Mismatch and Spike-Domain Max Pooling*, and a re-analysis of all valid records for the reliability of the
benchmark's energy verdicts. From v1.0, only the README and `requirements.txt` (one added line, `scipy`)
change, and the records of one invalid run are removed (see **Removed**).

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
- `analysis/energy_reliability/`: how reliable the energy verdicts of these records are. For every
  configuration, the per-operation energy at which the spiking network matches an 8-bit baseline, its spread
  across seeds and platforms, its sensitivity to the counting and pricing conventions, and the error rates of
  gates G1 and G2. The plan was fixed before the analysis and is reproduced unchanged; `RESULTS.md` gives each
  outcome, and the two analyses added after the plan are labelled as such. No new training.

**Trained weights (release assets)**
- `MR604_v1.1_weights_mnist_family.zip` (238 networks), `MR604_v1.1_weights_cifar10.zip` (31) and
  `MR604_v1.1_weights_cifar100.zip` (18): the weights of the 287 networks of valid runs whose final
  checkpoints could be found, from the thesis grids and their A100 and T4 replications to the networks
  trained for the paper. 262 were matched to their per-run records by the training history stored in both;
  the other 25 have no history to compare against and are flagged with the weaker check used.
  `docs/WEIGHTS.md` lists them, and the 72 networks whose weights were lost. Check downloaded assets with
  `python tier2/weights/check_weights.py <the three zips>`.

**Removed**
- `results/quarantined_a100_17aug`, the first A100 replication attempt (17 August 2026). Its spike counter
  also counted the latency benchmark's noise inputs, so its spike rates, energies and gate verdicts are
  invalid, and no reported figure uses it. Its records remain in the v1.0 tag for audit, and the weights of
  its 21 networks are not released.

**Corrected**
- The v1.0 README said trained weights were assets of a v1.0 release. No such release was published. The
  weights that survive are attached to this release instead, and `docs/WEIGHTS.md` names the 72 networks
  whose weights were lost and the three CIFAR checkpoints that stop short of their final epoch.

**Reproduce:** `pip install scipy`, then, from the repository root, `python tier2/analysis/reproduce_tier2.py`
for the conversion paper and `python analysis/energy_reliability/reliability.py` for the energy-reliability
analysis (`analysis/energy_reliability/README.md` lists its other scripts).
