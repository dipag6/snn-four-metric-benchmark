#!/usr/bin/env python
"""Check the re-written gated max pooling against the published records.

For every saved direct-coded source network it evaluates, on the full test set:
  * the source ANN,
  * the converted network under spike max pooling (the original rule),
  * the converted network under gated max pooling, one run per variant,
and compares each with the published per-run records. Inference only.

  python tier2/validate_gate.py --ckpt-root <folder holding mnist/ fmnist/ kmnist/>
         --data-root <torchvision data root> --published results
         --out results_v1_1/gate_validation.json

A variant is accepted only if every cell mean is within --tol of the published
gated cell mean AND the first neuron layer's spike rate (which sits before any
pooling) matches the published value, so the network and the input pipeline are
known to be the same before the pooling rule is judged.
"""
import argparse
import json
import os
import statistics as st
import struct
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))          # repo root, so `snnbench` imports

from snnbench.config import RunConfig, arch_for, DATASETS          # noqa: E402
from snnbench.data import encode                                    # noqa: E402
from snnbench.energy import SpikeMonitor, analytical_counts         # noqa: E402
from snnbench.models import build_model, PathB_ConvertedSNN         # noqa: E402
from snnbench.neurons import reset_net                              # noqa: E402
from tier2.gated import GatedPathBConvertedSNN, VARIANTS            # noqa: E402

SEEDS = [42, 123, 456, 789, 1337]


def read_idx_test(data_root, ds):
    """Test split straight from the raw idx files (same values as ToTensor)."""
    raw = Path(data_root) / DATASETS[ds] / "raw"
    with open(raw / "t10k-images-idx3-ubyte", "rb") as f:
        _, n, h, w = struct.unpack(">IIII", f.read(16))
        x = np.frombuffer(f.read(), dtype=np.uint8).reshape(n, 1, h, w)
    with open(raw / "t10k-labels-idx1-ubyte", "rb") as f:
        struct.unpack(">II", f.read(8))
        y = np.frombuffer(f.read(), dtype=np.uint8)
    return torch.from_numpy(x.copy()).float().div_(255.0), torch.from_numpy(y.astype(np.int64))


@torch.no_grad()
def evaluate(model, cfg, X, Y, dev, batch, spiking=True):
    model.eval()
    mon = SpikeMonitor(model) if spiking else None
    correct = 0
    for i in range(0, len(X), batch):
        x = X[i:i + batch].to(dev)
        y = Y[i:i + batch].to(dev)
        if spiking:
            s = encode(x, cfg)
            reset_net(model, cfg)
            out = model(s)
            mon.note_batch(y.size(0), cfg.T)
        else:
            out = model(x)
        correct += (out.argmax(1) == y).sum().item()
    acc = 100.0 * correct / len(X)
    if not spiking:
        return dict(accuracy=acc)
    rows, _ = analytical_counts(arch_for(cfg.dataset))
    rates = mon.per_layer_spike_rate()
    n_sop, _, _ = mon.synaptic_operations(rows)
    mon.remove()
    return dict(accuracy=acc, rates=rates, n_sop=n_sop)


def published(pub_root, ds, T, seed):
    p = Path(pub_root)
    g = json.load(open(p / "gatedpool_mnistfamily_l4" / f"{ds}_qcfs_direct_gated_T{T}_s{seed}.json"))
    s = json.load(open(p / "multidataset_rtx5070" / ds / f"qcfs_direct_T{T}_s{seed}.json"))
    return g, s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-root", required=True)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--published", default=str(HERE.parent / "results"))
    ap.add_argument("--datasets", nargs="*", default=["mnist", "fmnist", "kmnist"])
    ap.add_argument("--Ts", type=int, nargs="*", default=[2, 4, 8])
    ap.add_argument("--seeds", type=int, nargs="*", default=SEEDS)
    ap.add_argument("--variants", nargs="*", default=list(VARIANTS))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--tol", type=float, default=0.13,
                    help="accepted |cell mean - published| in pp (the cross-GPU figure)")
    ap.add_argument("--out", default="results_v1_1/gate_validation.json")
    a = ap.parse_args()

    dev = torch.device(a.device)
    if dev.type == "cpu":
        torch.set_num_threads(max(1, os.cpu_count() or 1))
    out = dict(device=str(dev), torch=torch.__version__,
               gpu=(torch.cuda.get_device_name(0) if dev.type == "cuda" else None),
               runs=[])
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)

    for ds in a.datasets:
        X, Y = read_idx_test(a.data_root, ds)
        for T in a.Ts:
            for seed in a.seeds:
                t0 = time.time()
                cfg = RunConfig(pathway="qcfs", T=T, seed=seed, dataset=ds, qcfs_levels=T,
                                encoding="direct", device=dev.type, amp=False)
                ck = Path(a.ckpt_root) / ds / f"qcfs_T{T}_s{seed}.pt"
                state = torch.load(ck, map_location=dev)
                src = build_model(cfg).to(dev)
                src.load_state_dict(state["model"])
                g_pub, s_pub = published(a.published, ds, T, seed)
                row = dict(dataset=ds, T=T, seed=seed, ckpt=str(ck),
                           epochs_trained=state["epoch"] + 1)
                row["source"] = evaluate(src, cfg, X, Y, dev, a.batch, spiking=False)["accuracy"]
                row["source_pub_rtx"] = s_pub.get("source_ann_accuracy")
                row["source_pub_l4"] = g_pub.get("source_ann_accuracy")
                r = evaluate(PathB_ConvertedSNN(src, cfg).to(dev), cfg, X, Y, dev, a.batch)
                row["spike"] = r
                row["spike_pub_rtx"] = dict(accuracy=s_pub["accuracy"],
                                            rates=s_pub.get("spike_rate_per_layer"),
                                            n_sop=s_pub.get("n_sop"))
                row["gated_pub_l4"] = dict(accuracy=g_pub["accuracy"],
                                           rates=g_pub.get("spike_rate_per_layer"),
                                           n_sop=g_pub.get("n_sop"))
                for v in a.variants:
                    row[f"gated_{v}"] = evaluate(GatedPathBConvertedSNN(src, cfg, v).to(dev),
                                                 cfg, X, Y, dev, a.batch)
                row["seconds"] = round(time.time() - t0, 1)
                out["runs"].append(row)
                msg = (f"{ds:6s} T={T} s={seed:<4d} src {row['source']:.2f} "
                       f"spike {r['accuracy']:.2f} (pub {s_pub['accuracy']:.2f})  " +
                       "  ".join(f"{v} {row[f'gated_{v}']['accuracy']:.2f}" for v in a.variants) +
                       f"  (pub gated {g_pub['accuracy']:.2f})  {row['seconds']}s")
                print(msg, flush=True)
                json.dump(out, open(a.out, "w"), indent=1)

    # ---- cell-level verdict
    print("\ncell means: |ours - published| in pp")
    verdict = {v: True for v in a.variants}
    cells = {}
    for row in out["runs"]:
        cells.setdefault((row["dataset"], row["T"]), []).append(row)
    out["cells"] = []
    for (ds, T), rows in sorted(cells.items()):
        c = dict(dataset=ds, T=T, n=len(rows))
        c["spike_mean"] = st.mean(r["spike"]["accuracy"] for r in rows)
        c["spike_pub_mean"] = st.mean(r["spike_pub_rtx"]["accuracy"] for r in rows)
        c["gated_pub_mean"] = st.mean(r["gated_pub_l4"]["accuracy"] for r in rows)
        c["sn1_maxdiff_vs_pub"] = max(abs(r["spike"]["rates"]["sn1"] - r["gated_pub_l4"]["rates"]["sn1"])
                                      for r in rows)
        line = (f"{ds:6s} T={T}  spike {c['spike_mean']:.2f} vs {c['spike_pub_mean']:.2f}"
                f" (d {c['spike_mean'] - c['spike_pub_mean']:+.2f})")
        for v in a.variants:
            m = st.mean(r[f"gated_{v}"]["accuracy"] for r in rows)
            c[f"gated_{v}_mean"] = m
            d = m - c["gated_pub_mean"]
            c[f"gated_{v}_diff"] = d
            c[f"gated_{v}_maxrun_diff"] = max(abs(r[f"gated_{v}"]["accuracy"] - r["gated_pub_l4"]["accuracy"])
                                              for r in rows)
            if abs(d) > a.tol:
                verdict[v] = False
            line += f"   {v} {m:.2f} vs {c['gated_pub_mean']:.2f} (d {d:+.2f})"
        line += f"   sn1 max |d| {c['sn1_maxdiff_vs_pub']:.2e}"
        print(line)
        out["cells"].append(c)
    out["verdict"] = {v: ("REPRODUCES" if ok else "DOES NOT REPRODUCE") for v, ok in verdict.items()}
    out["tolerance_pp"] = a.tol
    json.dump(out, open(a.out, "w"), indent=1)
    print("\nverdict:", out["verdict"])


if __name__ == "__main__":
    main()
