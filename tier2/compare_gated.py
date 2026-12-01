#!/usr/bin/env python
"""Compare newly computed records with the published ones, run by run.

  python tier2/compare_gated.py --ours  <results_v1_1/cifar10_l4>
                                --published results/cifar10_l4

Looks for gatedpool/qcfs_direct_gated_T*_s*.json and spike_reeval/qcfs_direct_T*_s*.json
under --ours and matches them with gatedpool/... and qcfs_direct_T*_s*.json under
--published. Prints the accuracy difference for every network present in both, so
the re-written gate can be checked on CIFAR the way it was checked on the MNIST
family. Exit status 1 if any difference exceeds --tol.
"""
import argparse
import json
import sys
from pathlib import Path


def load(p):
    try:
        return json.load(open(p))
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ours", required=True)
    ap.add_argument("--published", required=True)
    ap.add_argument("--tol", type=float, default=0.15)
    a = ap.parse_args()
    ours, pub = Path(a.ours), Path(a.published)
    worst = 0.0
    n = 0
    for kind, o_dir, p_dir, pat in (("gated", ours / "gatedpool", pub / "gatedpool", "qcfs_direct_gated_T*_s*.json"),
                                    ("spike", ours / "spike_reeval", pub, "qcfs_direct_T*_s*.json")):
        for f in sorted(o_dir.glob(pat)):
            mine, theirs = load(f), load(p_dir / f.name)
            if not mine or not theirs:
                print(f"{kind:5s} {f.stem:28s} ours {mine['accuracy'] if mine else '-':>6}  "
                      f"published: none (new network)")
                continue
            d = mine["accuracy"] - theirs["accuracy"]
            worst = max(worst, abs(d))
            n += 1
            print(f"{kind:5s} {f.stem:28s} ours {mine['accuracy']:6.2f}  published {theirs['accuracy']:6.2f}"
                  f"  diff {d:+.2f} pp   source {mine.get('source_ann_accuracy', 0):.2f} vs "
                  f"{theirs.get('source_ann_accuracy', float('nan')):.2f}")
    print(f"\n{n} networks compared; largest |difference| {worst:.2f} pp (tolerance {a.tol})")
    sys.exit(0 if worst <= a.tol else 1)


if __name__ == "__main__":
    main()
