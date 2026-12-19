# Energy-reliability analysis

This folder re-analyses the per-run records of this repository to measure how reliable the benchmark's
energy verdicts are. For every configuration it derives the per-operation energy at which the spiking
network matches an 8-bit baseline (the crossover), then measures how far that crossover moves across seeds
and platforms, how sensitive it is to the counting and pricing conventions, and how often gates G1 and G2
give the wrong answer. No network was trained or evaluated for it: it reads `results/` and `results_v1_1/`
only. It was written for a second journal manuscript, in preparation.

| File | What it is |
|---|---|
| `ANALYSIS_PLAN.md` | The questions, metrics, decision rules and predictions, fixed on 19 Dec 2026 at 09:15 UTC before any quantity was computed. Reproduced unchanged, so its paths (`an/...`) are those of the working copy of the scripts in this folder. |
| `load.py` | Reads every per-run record into one flat table. Files whose names start with `_` (gate summaries and run-environment files) are skipped. |
| `validate.py` | Loader check: recomputes operation counts, energies and crossovers already reported from these records, so a loading error shows before any new quantity is computed. |
| `reliability.py` | The planned analysis. Every number is printed to `output/reliability.out` and saved in `output/reliability.json`. |
| `post_plan.py` | Two analyses added after the plan and labelled as such. PP1 prices the 8-bit baseline at 0.23 pJ per MAC (Horowitz's measured int8 figure) instead of 4.6/16 = 0.2875 pJ. PP2 checks every record against the exact bound that a spiking layer cannot perform more than T times the MACs of its dense counterpart. |
| `figures.py` | Figures 1 to 3 from `output/reliability.json`, written to `figures/`. |
| `inventory.py` | Lists each record folder with the fields its records carry. |
| `RESULTS.md` | The outcome of every prediction, the deviations from the plan, and the post-plan results. |

## Reproduce

From the repository root, with the packages of `requirements.txt` (the analysis itself needs only NumPy,
SciPy and Matplotlib):

```
python analysis/energy_reliability/validate.py    > analysis/energy_reliability/output/validate_out.txt
python analysis/energy_reliability/reliability.py > analysis/energy_reliability/output/reliability.out
python analysis/energy_reliability/post_plan.py   > analysis/energy_reliability/output/post_plan.out
python analysis/energy_reliability/figures.py
```

`reliability.py` takes about ten seconds and the others a second or two. On 19 Dec 2026 (Python 3.13,
NumPy 2.5, SciPy 1.18, Matplotlib 3.11) all five files in `output/` and the three figures were reproduced
byte for byte from this tree.

## Data used

1,285 per-run records. 1,144 spiking records enter the energy analysis, in 242 configurations with at least
three networks. The average-pooling records carry `energy_comparable: false` and are left out of every
energy quantity. The first A100 replication attempt (17 August 2026) is not used: its spike counter also
counted the latency benchmark's noise inputs, so its rates and energies are invalid. It is not in the v1.1
tree, and `load.py` would skip it if it were.

The plan, the scripts and `RESULTS.md` were written with Claude (Anthropic), an AI assistant, as the plan
itself records. The records are the outputs of the experiments themselves.
