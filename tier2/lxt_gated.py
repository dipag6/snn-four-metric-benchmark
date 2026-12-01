#!/usr/bin/env python
"""Tier 3 part D: the gated pooling rule across the CIFAR-10 L x T matrix (VGG-11).

The nine CIFAR-10 L x T sources (L = 2, 4, 8; seeds 42, 123, 789) were evaluated at
T = 2, 4, 8, 16 under spike max pooling by `jobs.py windows`. This script evaluates the same
checkpoints at the same windows under the gated rule of tier2/gated.py, direct-coded input,
in the same way (lean_eval, the same configuration and seed handling). No training.

  python tier2/lxt_gated.py --ckpt-root checkpoints_v1_1/lxt --out-dir results_tier3/cifar10_lxt_gated

Records: <out-dir>/cifar10/qcfs_L{L}_T{T}_direct_gated_s{seed}.json. Resumable: an existing
record is skipped. Predictions: PREDICTIONS_tier3D.md, written before this was run.
"""
import argparse
import dataclasses
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import jobs  # noqa: E402  (puts the repository root on sys.path, as jobs.py does)
from jobs import (base_cfg, build_gated, build_model, device_of, lean_eval, log_env,  # noqa: E402
                  maybe_fake, quick_accuracy, save_json, sdata, set_seed)

import torch  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt-root", required=True, help="folder holding cifar10/qcfs_T{L}_s{seed}.pt")
    ap.add_argument("--dataset", default="cifar10", choices=["cifar10", "cifar100"])
    ap.add_argument("--Ls", type=int, nargs="+", default=[2, 4, 8])
    ap.add_argument("--Ts", type=int, nargs="+", default=[2, 4, 8, 16])
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 789])
    ap.add_argument("--variant", default="after")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--data-root", default="./data")
    ap.add_argument("--fake-data", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--allow-cpu", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args()
    maybe_fake(a)
    log_env(a.out_dir, "lxt-gated", a)
    ds = a.dataset
    for L in a.Ls:
        for seed in a.seeds:
            ck = Path(a.ckpt_root) / ds / f"qcfs_T{L}_s{seed}.pt"
            if not ck.exists() or ck.stat().st_size == 0:
                print(f"[{ds} L{L} s{seed}] missing or empty {ck} -- skipped")
                continue
            scfg = base_cfg(ds, pathway="qcfs", T=L, seed=seed, qcfs_levels=L,
                            data_root=a.data_root, amp=False)
            dev = device_of(scfg)
            st = torch.load(ck, map_location=dev, weights_only=False)
            if "epoch" in st and "cfg" in st and st["epoch"] + 1 < st["cfg"]["epochs"]:
                print(f"[{ds} L{L} s{seed}] checkpoint is from an INCOMPLETE run -- skipped")
                continue
            src = build_model(scfg).to(dev)
            src.load_state_dict(st["model"])
            src_acc = None
            for T in a.Ts:
                path = Path(a.out_dir) / ds / f"qcfs_L{L}_T{T}_direct_gated_s{seed}.json"
                if path.exists():
                    continue
                if src_acc is None:
                    _, tl = sdata.get_loaders(scfg)
                    src_acc = quick_accuracy(src, tl, scfg, dev)
                c = dataclasses.replace(scfg, T=T, encoding="direct")
                set_seed(seed)
                r = lean_eval(build_gated(src, c, a.variant).to(dev), c, dev)
                r.update(tag=path.stem, dataset=ds, L=L, T=T, seed=seed, encoding="direct",
                         source_ann_accuracy=src_acc, conversion_loss_pp=src_acc - r["accuracy"],
                         pooling="gated_maxpool_rueckauer2017", gate_variant=a.variant,
                         gate_impl="tier2/gated.py", source_checkpoint=str(ck), device=str(dev))
                print(f"[{ds} L{L} T{T} gated s{seed}] {r['accuracy']:.2f}% (source {src_acc:.2f})")
                save_json(path, r)


if __name__ == "__main__":
    main()
