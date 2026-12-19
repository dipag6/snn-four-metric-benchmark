# Trained weights (v1.1)

The v1.1 release carries the trained weights of 287 networks as three release assets. They are not in the git tree. Every network of a valid run whose final checkpoint could be found is included, from the thesis grids and their replications to the networks trained for the journal paper.

| Asset | Networks | Size |
|---|---|---|
| `MR604_v1.1_weights_mnist_family.zip` | 238 | 417 MB |
| `MR604_v1.1_weights_cifar10.zip` | 31 | 1.19 GB |
| `MR604_v1.1_weights_cifar100.zip` | 18 | 692 MB |

Each file holds the network's state dict (`model`), the run configuration (`cfg`), the index of the last epoch (`epoch`) and the per-epoch training history (`history`). The optimiser and scheduler state were dropped. The rate-regularised networks also keep `lam` and `target`, the weight and target of the rate penalty.

To use a network, load its file with `torch.load(path, map_location="cpu", weights_only=True)`, build the model with `snnbench.models.build_model(snnbench.config.RunConfig(**cfg))`, passing only the keys of `cfg` that `RunConfig` defines (files from the thesis carry one more, `legacy_pil_loader`), and call `load_state_dict(ckpt["model"])`. The dose-test networks (`post_thesis_cifar10_poolmix_k*`) load into the standard VGG-11 without complaint, because pooling has no weights, but they have to be rebuilt with `tier2/poolmix.py` to get their pooling right.

`docs/weights/weights_manifest.jsonl` has one line per network: the asset and path of its file, its SHA-256, its per-run record, the check that tied the two together and where the file was found. `docs/weights/SHA256SUMS.txt` lists the checksums alone.

## How each file was tied to its record

Every released network finished training (its last epoch is the configured last epoch and its history has one entry per epoch) and has finite weights. 262 of the 287 were matched to their per-run record by the training history stored in both: the train loss, train accuracy, test accuracy and learning rate agree at every epoch to full floating-point precision, which ties each file to the run that wrote its record. For the 122 QCFS sources among them, the learned clipping thresholds also equal the record's `qcfs_lambdas` to float32 precision.

The other 25 have a record without a history, or no per-run record at all. The manifest flags each one with the weaker check used:

- 9 NMIST direct-training networks: the last test accuracy in the stored history is within 0.03 points of the record. This is consistent with identity but does not prove it.
- 6 rate-regularised direct-training networks (three each from the RTX 5070 and T4 arms): the rate-penalty weight and target stored in the file equal the record's.
- 8 QCFS sources of the two G2 seed escalations, which have no per-run record: each was converted again on a CPU. With direct input at T = 8 they give 97.15, 96.04, 97.47 and 97.73 % against 97.14, 96.08, 97.47 and 97.73 % recorded; with rate input at T = 2 they fall within 0.26 points of the recorded values, about one standard deviation of the input-spike sampling. As a calibration, the primary-grid source `qcfs_T8_s42`, matched by its history, gives 95.64 % on the CPU against 95.67 % recorded.
- 2 conventional baselines of the T4 4-bit escalation: the escalation record stores only their quantised accuracies, so nothing ties the files to it beyond their names, seeds and folder.

Final test accuracy is not used as the test where a history exists. For rate-coded direct training, the last test accuracy in a checkpoint's history differs from its record's accuracy by as much as 1.2 points (CIFAR-100, T = 4, seed 123) even when the two histories are identical, because the record's figure comes from a separate evaluation with a fresh draw of input spikes.

## What is released

| Set | Platform | Networks | Used in |
|---|---|---|---|
| MNIST primary grid (ANN, QCFS T = 2, 4, 8, STBP T = 4, 8, 16; seeds 42, 123, 789) | RTX 5070 Laptop | 21 | thesis Tables 4.1–4.4, F.1–F.3, F.14 |
| MNIST diagnostic arms (G2 escalation sources at seeds 456 and 1337; rate-regularised STBP) | RTX 5070 Laptop | 7 | thesis Sec. 4.3, Tables F.11, F.12 |
| five-seed grid on MNIST, Fashion-MNIST, KMNIST (35 each) and NMIST (9) | RTX 5070 Laptop | 114 | thesis Tables 4.7–4.9; paper Secs. 4–6 |
| second training of the MNIST primary grid | A100 (Colab) | 21 | thesis Tables F.5–F.8, F.16; paper Sec. 6.3 |
| third training of the MNIST primary grid | T4 (Colab) | 21 | thesis Tables 4.6, F.9, F.10, F.13; paper Secs. 4.1, 6.1, 6.3 |
| T4 diagnostic arms (G2 escalation seeds 1011 and 2027, rate-regularised STBP, 4-bit escalation baselines) | T4 (Colab) | 9 | thesis Secs. 4.3, 4.8 |
| direct training with direct-coded input, T = 8 (MNIST, Fashion-MNIST, KMNIST; 5 seeds) | RTX 5070 Laptop | 15 | paper Sec. 5.5, Table 7 |
| ten more Fashion-MNIST QCFS sources at each L = 2, 4, 8 | RTX 5070 Laptop | 30 | paper Sec. 4.3 |
| published CIFAR-10 VGG-11 grid (ANN, QCFS T = 2, 4, 8 at 5 seeds, STBP T = 4, 8, 16 at 3 seeds) | L4 (Colab) | 12 | thesis Tables 4.10, F.17; paper Sec. 7.1 |
| VGG-11 QCFS sources at L = 2, 4, 8 (seeds 42, 123, 789) | RTX 5070 Laptop | 9 | paper Sec. 7.3, Table 14 |
| dose test, max pooling at none of the five stages | RTX 5070 Laptop | 3 | paper Sec. 7.4, Table 15 |
| dose test, max pooling at the deepest stage only | RTX 5070 Laptop | 3 | paper Sec. 7.4, Table 15 |
| dose test, max pooling at the deepest three stages | RTX 5070 Laptop | 3 | paper Sec. 7.4, Table 15 |
| CIFAR-10 direct training, T = 16, seed 1337 | RTX 5070 Laptop | 1 | paper Sec. 7.1, Table 11 |
| published CIFAR-100 VGG-11 grid (ANN, QCFS T = 2, 4, 8, STBP T = 4, 8, 16; 3 seeds) | L4 (Colab) | 13 | thesis Table 4.11; paper Sec. 7.2, Table 13 |
| five lost CIFAR-100 QCFS sources trained again at their seeds | RTX 5070 Laptop | 5 | paper Sec. 7.2, Table 13 |

## What is not released

Three CIFAR checkpoints come from the runs that wrote the records, since their histories are the first epochs of the recorded ones, but they were saved before training ended and so are not the reported networks: CIFAR-10 `qcfs_T2_s42` (epoch 98 of 120) and `qcfs_T4_s456` (epoch 113), and CIFAR-100 `qcfs_T2_s789` (epoch 52).

The 21 networks of the first A100 replication attempt (17 August 2026) are not released either. That run's spike counter also counted the latency benchmark's noise inputs, so its spike rates, energies and gate verdicts are invalid, and no reported figure uses it. Its records were removed from the tree in v1.1 and remain in the v1.0 tag for audit.

72 networks have per-run records but no surviving weights:

- 20 of the 48 networks of the published CIFAR grids, lost to a fault in synchronising the project archive with Google Drive. Twelve files are zero bytes, left by interrupted uploads: CIFAR-10 `ann_s789`, `qcfs_T2_s123`, `qcfs_T2_s1337`, `qcfs_T2_s456`, `qcfs_T4_s123`, `qcfs_T4_s1337`, `qcfs_T8_s123`, `qcfs_T8_s42`, `qcfs_T8_s456`, `qcfs_T8_s789`; CIFAR-100 `ann_s42`, `qcfs_T8_s789`. Eight have no copy on Drive or on the project computers: CIFAR-10 `qcfs_T2_s789`, `qcfs_T8_s1337`, `stbp_T4_s42`; CIFAR-100 `qcfs_T4_s123`, `qcfs_T4_s42`, `qcfs_T4_s789`, `stbp_T16_s42`, `stbp_T8_s42`.
- 52 networks trained on Colab for the journal paper with notebooks that did not write to Drive: the 45 average-pooling sources (`results_v1_1/avgpool`), the two retrained CIFAR-10 sources (`results_v1_1/cifar10_l4_retrained`) and five of the six added CIFAR-10 direct-training seeds (`results_v1_1/cifar10_t4_stbp_seeds`). Each run's records were downloaded when it finished; its checkpoint stayed on the runtime's disk and was lost with it.

The conventional networks at seeds 456 and 1337 used in the RTX 5070 4-bit escalation (`results/arms_rtx5070/_quant_escalation.json`) could not be tied to any surviving file, because that record holds only quantised accuracies.

No reported number depends on the missing files: every record was written when its network finished training, and every number in the thesis and the paper is computed from the records.

## Checking the assets

From a checkout of v1.1, with the assets downloaded:

```
python tier2/weights/check_weights.py MR604_v1.1_weights_mnist_family.zip MR604_v1.1_weights_cifar10.zip MR604_v1.1_weights_cifar100.zip
```

It checks each file's SHA-256, that it loads with `weights_only=True`, that training finished, and, for the networks matched by history, that the stored history (and the clipping thresholds) still equal the record's. `tier2/weights/package_weights.py` is the script that selected and packaged the files from the project archive.
