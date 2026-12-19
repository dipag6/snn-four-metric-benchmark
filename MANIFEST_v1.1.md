# v1.1 manifest

What v1.1 adds to the v1.0 tag. Per-run records are counted without the `_env_*.json` run-environment
files that accompany them; each environment file gives the GPU, torch build, code tag and arguments of its
run.

| Folder | Records | Produced by | Machine |
|---|---|---|---|
| `results_v1_1/lxt_cpu/{mnist,fmnist,kmnist}` | 270 | `tier2/scripts/run_lxt_cpu.sh` (`jobs.py windows`, L = 2, 4, 8 × T = 2, 4, 8 × direct, rate × 5 seeds) | CPU |
| `results_v1_1/avgpool/{mnist,fmnist,kmnist}` | 90 | `jobs.py avgpool` (45 sources, each converted under both codes) | Colab T4 |
| `results_v1_1/stbp_direct/{mnist,fmnist,kmnist}` | 15 | `jobs.py stbp-direct` via `tier2/run_rtx.ps1` | RTX 5070 Laptop |
| `results_v1_1/cifar10_t4_stbp_seeds` | 5 | `jobs.py cifar-train` (STBP T = 16 s456; T = 8 and T = 4 at s456 and s1337) | Colab T4 |
| `results_v1_1/cifar10_rtx5070_stbp_seeds` | 1 | `jobs.py cifar-train` (STBP T = 16 s1337) | RTX 5070 Laptop |
| `results_v1_1/cifar10_l4_retrained` | 8 | `jobs.py cifar-train` and `gated-eval` (QCFS T = 2 s789, T = 8 s1337; both pooling rules) | Colab L4 |
| `results_v1_1/cifar10_l4_gate_check` | 4 | `jobs.py gated-eval` (T = 4 s42 and s789) | Colab L4 |
| `results_v1_1/cifar100_l4_gated` | 8 | `jobs.py gated-eval` (T = 2 s42, s123; T = 8 s42, s123) | Colab L4 |
| `results_v1_1/windows_cpu/{mnist,fmnist}` | 32 | `jobs.py windows` (L = 8 sources at T = 16, 32, 64; complete for MNIST direct T = 64 and Fashion-MNIST rate, partial elsewhere) | CPU |
| `results_v1_1/gate_check_mnistfamily_cpu` | 1 | `tier2/validate_gate.py` (45 networks, one summary record) | CPU |
| `results_v1_1/fmnist_rtx5070_extra_sources/fmnist` | 60 | `jobs.py qcfs-train` (Fashion-MNIST, L = 2, 4, 8 × 10 seeds; rate and direct records) via `run_tier3.ps1` part A | RTX 5070 Laptop |
| `results_v1_1/fmnist_rtx5070_lxt/fmnist` | 180 | `jobs.py windows` on those sources (T = 2, 4, 8 × both codes) | RTX 5070 Laptop |
| `results_v1_1/cifar100_rtx5070_retrained` | 10 | `jobs.py cifar-train` (QCFS T = 8 s789; T = 4 s42, s123, s789; T = 2 s789) via `run_tier3.ps1` part B | RTX 5070 Laptop |
| `results_v1_1/cifar100_rtx5070_gated` | 10 | `jobs.py gated-eval` on those five networks | RTX 5070 Laptop |
| `results_v1_1/cifar10_rtx5070_lxt_sources` | 18 | `jobs.py cifar-train` (QCFS L = T = 2, 4, 8 × seeds 42, 123, 789) via `scripts/run_lxt_cifar.ps1` | RTX 5070 Laptop |
| `results_v1_1/cifar10_rtx5070_lxt/cifar10` | 72 | `jobs.py windows` on those sources (T = 2, 4, 8, 16 × both codes) | RTX 5070 Laptop |
| `results_v1_1/cifar10_rtx5070_lxt_gated/cifar10` | 36 | `tier2/lxt_gated.py` (gated rule, direct input, T = 2, 4, 8, 16) via `run_tier3d.ps1` | RTX 5070 Laptop |
| `results_v1_1/cifar10_rtx5070_poolmix` | 24 | `jobs.py poolmix` (k = 0, 1, 3 trained; k = 5 from the L = 8 sources above; both rules) via `run_tier3.ps1` part C | RTX 5070 Laptop |

| File | Purpose |
|---|---|
| `tier2/PREDICTIONS.md`, `tier2/PREDICTIONS_tier3.md`, `tier2/PREDICTIONS_tier3D.md` | predictions written before the runs (unchanged; tier 3 at 09:18 UTC and part D at 14:51 UTC on 28 Nov 2026) |
| `tier2/RESULTS_v1_1.md` | each outcome against its prediction |
| `tier2/analysis/reproduce_tier2.py` | recomputes the paper's numbers from these records (all 844) |
| `docs/RELEASE_NOTES_v1.1.md` | release text |
| `docs/WEIGHTS.md`, `docs/weights/weights_manifest.jsonl`, `docs/weights/SHA256SUMS.txt` | the trained weights released as assets: what is in them, how each file was matched to its record, and the networks whose weights were lost |
| `tier2/weights/check_weights.py`, `tier2/weights/package_weights.py` | checks downloaded weight assets against the manifest and the records; the script that selected and packaged them |
| `analysis/energy_reliability/` | the energy-reliability analysis of these records and the v1.0 records: the plan fixed before it (19 Dec 2026, 09:15 UTC), the scripts, their output, three figures and the results; see its `README.md` |

Removed from the tree: `results/quarantined_a100_17aug`, the first A100 replication attempt (17 Aug 2026), whose spike counter also counted the latency benchmark's noise inputs. No reported figure uses it, and it remains in the v1.0 tag.

Release assets (not in the git tree): `MR604_v1.1_weights_mnist_family.zip` (238 networks, 417 MB), `MR604_v1.1_weights_cifar10.zip` (31 networks, 1.19 GB) and `MR604_v1.1_weights_cifar100.zip` (18 networks, 692 MB). Not included anywhere: the operational logs of the cloud sessions.
