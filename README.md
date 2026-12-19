# snn-four-metric-benchmark

Code and result files for the MR604 Master of ICT Research thesis
*Spiking Neural Networks for Image Recognition*
(Deepak Gajmer, MIT251589, Melbourne Institute of Technology, 2026).

The benchmark (U4M-T) reports four metrics for every configuration (top-1 accuracy, latency per platform, per-layer spike rate, and energy at 0.9 pJ and 1.89 pJ per synaptic operation) and applies four validity gates before any energy figure is used:

| Gate | Test |
|---|---|
| G1 | every spiking layer satisfies s_l < (E_MAC / E_AC) / T at both constants |
| G2 | seed standard deviation of accuracy < 1 pp (3 seeds, escalate to 5) |
| G3 | GPU and CPU latency reported separately, never aggregated |
| G4 | every SNN energy figure reported at both constants |

## Layout

| Path | Contents |
|---|---|
| `snnbench/` | models, neurons (PLIF, IF), QCFS, encoders, energy model, gates, evaluation engine (incl. gated max pooling) |
| `run.py`, `analyse.py` | training/evaluation grid and table/figure generation |
| `arms/` | diagnostic arms: post-training quantisation, spike-rate regularisation, G2 escalation driver |
| `tools/` | install checks and the instrumentation verification script (predicts the 75,520-MAC fvcore residue) |
| `MR604_CIFAR_Colab.ipynb`, `patch_cifar.py` | CIFAR-10/100 VGG-11 extension |
| `results/` | one JSON per configuration and seed, as used in the thesis |
| `docs/` | step-by-step run guides (Colab, RTX 5070) |

## Result sets and the thesis tables they support

| Folder | Platform | Thesis |
|---|---|---|
| `results/primary_rtx5070` | RTX 5070 Laptop | Tables 4.1–4.4, F.1–F.3, F.14 |
| `results/arms_rtx5070` | RTX 5070 Laptop | Table 4.1 quantised rows, Section 4.3 escalation (`_quant_escalation.json`), Tables F.11, F.12 |
| `results/replication_a100` | A100-SXM4-40GB | Tables F.5–F.8, F.16 |
| `results/multidataset_rtx5070` | RTX 5070 Laptop (corrected pass) | Tables 4.7–4.9 |
| `results/gatedpool_mnistfamily_l4` | L4, inference only | Table 4.5 |
| `results/cifar10_l4`, `results/cifar100_l4` | L4 (Colab) | Tables 4.10, 4.11, F.17 |
| `results/t4_third_platform` | NVIDIA T4 (Colab) | Table F.13 |
| `results/t4_arms` | NVIDIA T4 (Colab) | Section 4.8 arms A, B and D; Section 4.3 second five-seed 4-bit escalation (`_quant_escalation.json`) |
| `results/t4_ltsweep` | NVIDIA T4 (Colab), inference only | Tables 4.6, F.9, F.10 |
| `results/arms_rtx5070/pooling_bias.md` | RTX 5070 Laptop | Table F.15 |

The T4 networks are a separate training of the grid: the training history stored in each file of `results/t4_third_platform` matches neither the RTX 5070 grid nor the A100 replication. The quantisation-depth matrix (`results/t4_ltsweep`) and the second 4-bit escalation reuse those networks; the escalation adds two further conventional baselines at seeds 456 and 1337. No latency from a T4 run is used (gate G3).

The first A100 replication attempt (17 August 2026) is not in the v1.1 tree. Its spike counter also counted the latency benchmark's noise inputs, so its spike rates, energies and gate verdicts are invalid (thesis Section 3.16), and no reported figure uses it. Its records remain in the v1.0 tag (`results/quarantined_a100_17aug`) so the fault can be checked.

Check value: the mean `edp_th` of `results/primary_rtx5070/stbp_T4_s*.json` is 6.9968 (thesis Table F.3: 6.997).

Trained weights are not in the git tree. The v1.1 release carries the weights of 287 networks as three assets, every network of a valid run whose final checkpoint could be found, from the thesis grids and their A100 and T4 replications to the networks trained for the journal paper. Each file was matched to its per-run record before release, by the training history stored in both wherever the record has one. [`docs/WEIGHTS.md`](docs/WEIGHTS.md) lists what is released, how each file was checked, and the 72 networks whose weights did not survive: 20 of the 48 networks of the published CIFAR grids, lost to a fault in synchronising the project archive with Google Drive, and 52 networks trained on Colab for the journal paper without a copy to Drive. Three more CIFAR checkpoints stop short of their final epoch (CIFAR-10 `qcfs_T2_s42` at epoch 98 and `qcfs_T4_s456` at epoch 113, CIFAR-100 `qcfs_T2_s789` at epoch 52, of 120) and are not released. Every record was written when its network finished training, so no reported number depends on the missing files. `tier2/weights/check_weights.py` checks downloaded assets against the manifest and the records.

## v1.1: experiments added for the journal paper

The journal paper *Two Mechanisms of Residual Accuracy Loss in ANN-to-SNN Conversion: Quantisation-Depth Mismatch and Spike-Domain Max Pooling* adds experiments
that were run after the thesis was submitted. Their code is in `tier2/` and their per-run records in
`results_v1_1/`. `tier2/PREDICTIONS.md`, `tier2/PREDICTIONS_tier3.md` and `tier2/PREDICTIONS_tier3D.md` are the
predictions written before those runs, reproduced unchanged, and `tier2/RESULTS_v1_1.md` gives each outcome.
`MANIFEST_v1.1.md` lists every folder.

| Folder | Platform | Paper | Records |
|---|---|---|---|
| `results_v1_1/lxt_cpu` | CPU, inference only | Section 4, Table 3, Fig. 1: quantisation depth L against timestep count T on the 45 five-seed grid sources, three datasets | 270 |
| `results_v1_1/avgpool` | NVIDIA T4 (Colab) | Section 5.4, Table 6: sources trained with average pooling | 90 |
| `results_v1_1/stbp_direct` | RTX 5070 Laptop | Section 5.5, Table 7: direct training at T = 8 with direct-coded input | 15 |
| `results_v1_1/cifar10_t4_stbp_seeds`, `results_v1_1/cifar10_rtx5070_stbp_seeds` | NVIDIA T4 (Colab), RTX 5070 Laptop | Section 7.1, Table 11: CIFAR-10 direct training at seeds 456 and 1337 | 6 |
| `results_v1_1/cifar10_l4_retrained` | L4 (Colab) | Section 7.1, Tables 10 and 11: the two lost CIFAR-10 sources trained again, under both pooling rules | 8 |
| `results_v1_1/cifar100_l4_gated` | L4 (Colab) | Section 7.2, Table 13: both pooling rules on the four surviving CIFAR-100 sources | 8 |
| `results_v1_1/cifar10_l4_gate_check` | L4 (Colab) | Section 3.3: the re-implemented gate against two published CIFAR-10 records | 4 |
| `results_v1_1/gate_check_mnistfamily_cpu` | CPU, inference only | Section 3.3: the re-implemented gate against the 45 published shallow-backbone gated records | 1 |
| `results_v1_1/windows_cpu` | CPU, inference only | Section 6.2: longer windows on the L = 8 sources | 32 |
| `results_v1_1/fmnist_rtx5070_extra_sources`, `results_v1_1/fmnist_rtx5070_lxt` | RTX 5070 Laptop | Section 4.3: ten more Fashion-MNIST sources per depth and their L × T matrix | 60 + 180 |
| `results_v1_1/cifar100_rtx5070_retrained`, `results_v1_1/cifar100_rtx5070_gated` | RTX 5070 Laptop | Section 7.2, Table 13: the five lost CIFAR-100 sources trained again, under both pooling rules | 10 + 10 |
| `results_v1_1/cifar10_rtx5070_lxt_sources`, `results_v1_1/cifar10_rtx5070_lxt` | RTX 5070 Laptop | Section 7.3, Table 14: nine VGG-11 sources at L = 2, 4, 8 and their L × T matrix under spike max pooling | 18 + 72 |
| `results_v1_1/cifar10_rtx5070_lxt_gated` | RTX 5070 Laptop | Section 7.3, Table 14: the same nine sources under the gated rule | 36 |
| `results_v1_1/cifar10_rtx5070_poolmix` | RTX 5070 Laptop | Section 7.4, Table 15: the pooling-stage dose test | 24 |

| Path | Contents |
|---|---|
| `tier2/jobs.py` | every job (average-pooling sources, direct-input direct training, CIFAR training, gated evaluation, windows, QCFS source training, the pooling-stage dose test) |
| `tier2/poolmix.py`, `tier2/lxt_gated.py` | VGG-11 with max pooling at only the deepest k stages; the gated rule across the VGG-11 L × T matrix |
| `tier2/gated.py` | gated max pooling, re-implemented: the original implementation was not kept |
| `tier2/avgpool.py`, `tier2/validate_gate.py`, `tier2/compare_gated.py` | average-pooling backbone; checks of the gate against the published records |
| `tier2/run_rtx.ps1`, `tier2/scripts/` | drivers for the RTX 5070 and the CPU (`run_tier3.ps1` and `run_tier3d.ps1` wrote to `results_tier3\`; their records are filed here under the names above) |
| `tier2/colab_driver.py`, `tier2/colab/` | the Colab notebooks, driver and monitor used for the T4 and L4 runs |
| `tier2/analysis/reproduce_tier2.py` | recomputes every number the paper takes from these records: `python tier2/analysis/reproduce_tier2.py` |

Accuracy, spike counts and modelled energy depend on the machine only through floating-point rounding (at
most 0.09 pp per network between an L4 and a CPU); latency depends on it heavily, and no latency is compared
across machines. The energy fields of the average-pooling records are not comparable with the other
arms (the averaged input to the second convolution is charged as multiply-accumulates) and are not used.

## v1.1: energy-reliability analysis

`analysis/energy_reliability/` re-analyses the records above, with no new training, to measure how reliable the
benchmark's energy verdicts are: the per-operation energy at which each spiking network matches an 8-bit baseline,
its spread across seeds and platforms, its sensitivity to the counting and pricing conventions, and the error rates
of gates G1 and G2. `ANALYSIS_PLAN.md` fixed the questions and predictions before the analysis, and `RESULTS.md`
gives each outcome. `python analysis/energy_reliability/reliability.py` reproduces every number; the folder's
README lists the other scripts.

## Install

```
pip install torch torchvision          # pick the CUDA build for your GPU (RTX 50-series needs cu128)
pip install -r requirements.txt
python tools/check_install.py
python tools/verify_instrumentation.py
```

See `docs/RUNNING.md` for the full grid commands.

## Licence

MIT, see `LICENSE`.
