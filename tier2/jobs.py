#!/usr/bin/env python
"""Tier 2 experiment runner for the conversion paper (v1.1 additions).

Run from the repository root (the v1.0 tag of snn-four-metric-benchmark) with this
folder copied in as ./tier2. Every job is resumable and skips runs whose result file
already exists, so after a disconnect you re-run the same command.

  python tier2/jobs.py cifar-train  --dataset cifar10 --runs stbp:4:456 qcfs:2:789 ...
  python tier2/jobs.py gated-eval   --dataset cifar10 --nets 2:42 4:456 ... --src-ckpt-dir DIR
  python tier2/jobs.py avgpool      --datasets mnist fmnist kmnist
  python tier2/jobs.py stbp-direct  --datasets mnist fmnist kmnist --Ts 8
  python tier2/jobs.py windows      --ckpt-root DIR --datasets mnist fmnist kmnist

Nothing here changes snnbench/: the original grid code is used as published, and the
new pieces (gated pooling, average pooling, Drive mirroring) live in this folder.
"""
import argparse
import dataclasses
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

import snnbench.data as sdata                                   # noqa: E402
import snnbench.engine as sengine                               # noqa: E402
from snnbench.config import RunConfig, arch_for, CIFAR_BATCH    # noqa: E402
from snnbench.engine import (train_one, evaluate_four_metrics,   # noqa: E402
                             quick_accuracy, device_of, set_seed)
from snnbench.models import build_model, build_converted, PathB_ConvertedSNN  # noqa: E402
from snnbench.energy import SpikeMonitor, analytical_counts      # noqa: E402
from snnbench.neurons import reset_net                           # noqa: E402

from tier2.gated import build_gated                              # noqa: E402
from tier2.avgpool import AvgPoolQCFSSourceANN, AvgPoolConvertedSNN   # noqa: E402
from tier2.drive_mirror import DriveMirror                       # noqa: E402

SEEDS5 = [42, 123, 456, 789, 1337]
CIFAR = ("cifar10", "cifar100")
SMOKE = {"on": False}


# ----------------------------------------------------------------- helpers
def log_env(out_dir, job, args):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    try:
        git = subprocess.run(["git", "describe", "--tags", "--always", "--dirty"],
                             cwd=ROOT, capture_output=True, text=True).stdout.strip()
    except Exception:
        git = None
    env = dict(job=job, args=vars(args), time_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
               torch=torch.__version__, cuda=torch.version.cuda,
               gpu=(torch.cuda.get_device_name(0) if torch.cuda.is_available() else None),
               python=platform.python_version(), host=platform.node(), git=git)
    with open(out / f"_env_{job}_{int(time.time())}.json", "w") as f:
        json.dump(env, f, indent=2, default=str)
    print(f"[env] {env['gpu'] or 'CPU'}  torch {env['torch']}  code {git}")
    if not torch.cuda.is_available() and not getattr(args, "allow_cpu", False):
        sys.exit("No CUDA GPU visible. In Colab: Runtime > Change runtime type > L4 GPU. "
                 "(Use --allow-cpu only for smoke tests.)")
    return env


def save_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2, default=str)
    os.replace(tmp, path)
    print(f"  -> saved {path}")


def base_cfg(dataset, **kw):
    """The grid's settings for a dataset: batch 128 / eval 128 on CIFAR, 256 otherwise."""
    if dataset in CIFAR:
        kw.setdefault("batch_size", CIFAR_BATCH)
        kw.setdefault("eval_batch_size", CIFAR_BATCH)
    else:
        kw.setdefault("batch_size", 256)
        kw.setdefault("eval_batch_size", 256)
    kw.setdefault("backend", "spikingjelly")
    kw.setdefault("amp", True)
    if SMOKE["on"]:                       # smoke tests only: skip the long latency timing
        kw.update(gpu_latency_reps=10, cpu_latency_reps=2, latency_warmup=10)
    return RunConfig(dataset=dataset, **kw)


def fake_loaders_factory(n_train=64, n_test=64):
    """SMOKE TESTS ONLY: random tensors of the right shape, a few batches."""
    def fake(cfg):
        a = arch_for(cfg.dataset)
        g = torch.Generator().manual_seed(cfg.seed)
        xs = torch.rand(n_train + n_test, a["in_channels"], a["input_hw"], a["input_hw"], generator=g)
        ys = torch.randint(0, a["num_classes"], (n_train + n_test,), generator=g)
        tr = torch.utils.data.TensorDataset(xs[:n_train], ys[:n_train])
        te = torch.utils.data.TensorDataset(xs[n_train:], ys[n_train:])
        return (torch.utils.data.DataLoader(tr, batch_size=min(cfg.batch_size, 16), shuffle=True),
                torch.utils.data.DataLoader(te, batch_size=min(cfg.eval_batch_size, 16)))
    return fake


def maybe_fake(args):
    if getattr(args, "fake_data", False):
        SMOKE["on"] = True
        f = fake_loaders_factory()
        sdata.get_loaders = f
        sengine.get_loaders = f
        print("[smoke] FAKE DATA -- results are meaningless, for pipeline testing only")


def lean_eval(model, cfg, dev):
    """Accuracy, per-layer spike rate and synaptic operations; no latency timing."""
    _, test_loader = sdata.get_loaders(cfg)
    model.eval()
    mon = SpikeMonitor(model)
    correct = tot = 0
    with torch.no_grad():
        for x, y in test_loader:
            x, y = x.to(dev), y.to(dev)
            s = sdata.encode(x, cfg)
            reset_net(model, cfg)
            out = model(s)
            mon.note_batch(y.size(0), cfg.T)
            correct += (out.argmax(1) == y).sum().item()
            tot += y.size(0)
    rows, _ = analytical_counts(arch_for(cfg.dataset))
    rates = mon.per_layer_spike_rate()
    n_sop, n_mac, _ = mon.synaptic_operations(rows)
    mon.remove()
    return dict(accuracy=100.0 * correct / tot, n_test=tot, spike_rate_per_layer=rates,
                spike_rate_mean=sum(rates.values()) / max(len(rates), 1),
                n_sop=n_sop, n_mac_residue=n_mac)


# ----------------------------------------------------------------- jobs
def job_cifar_train(a):
    """Train CIFAR configurations exactly as the original grid did (cifar_grid
    settings), with checkpoints on local disk mirrored to Drive."""
    import run as runmod                     # the published driver: train + evaluate + save
    maybe_fake(a)
    log_env(a.out_dir, "cifar-train", a)
    for spec in a.runs:
        pathway, T, seed = spec.split(":")
        T, seed = int(T), int(seed)
        cfg = base_cfg(a.dataset, pathway=pathway, T=T, seed=seed, epochs=a.epochs,
                       qcfs_levels=(T if pathway == "qcfs" else 8), encoding="rate",
                       out_dir=a.out_dir, ckpt_dir=a.ckpt_dir, data_root=a.data_root)
        print(f"\n### {a.dataset} {cfg.tag}  grad_clip={cfg.grad_clip}  batch={cfg.batch_size}")
        with DriveMirror(a.ckpt_dir, a.drive_ckpt_dir, a.mirror_interval):
            runmod.run_config(cfg, skip_if_done=True)


def job_gated_eval(a):
    """Both pooling rules on the same saved QCFS sources, direct-coded input."""
    maybe_fake(a)
    log_env(a.out_dir, "gated-eval", a)
    for spec in a.nets:
        T, seed = (int(v) for v in spec.split(":"))
        cfg = base_cfg(a.dataset, pathway="qcfs", T=T, seed=seed, qcfs_levels=T,
                       encoding="direct", out_dir=a.out_dir, data_root=a.data_root)
        g_path = Path(a.out_dir) / "gatedpool" / f"qcfs_direct_gated_T{T}_s{seed}.json"
        s_path = Path(a.out_dir) / "spike_reeval" / f"qcfs_direct_T{T}_s{seed}.json"
        if g_path.exists() and s_path.exists():
            print(f"[T{T} s{seed}] done -- skipping")
            continue
        ck = Path(a.src_ckpt_dir) / f"qcfs_T{T}_s{seed}.pt"
        if not ck.exists() or ck.stat().st_size == 0:
            print(f"[T{T} s{seed}] source checkpoint missing or zero bytes: {ck} -- skipped")
            continue
        dev = device_of(cfg)
        st = torch.load(ck, map_location=dev, weights_only=False)
        if st["epoch"] + 1 < st["cfg"]["epochs"]:
            print(f"[T{T} s{seed}] checkpoint is from an INCOMPLETE run -- skipped")
            continue
        set_seed(seed)
        src = build_model(cfg).to(dev)
        src.load_state_dict(st["model"])
        _, tl = sdata.get_loaders(cfg)
        src_acc = quick_accuracy(src, tl, cfg, dev)
        print(f"[T{T} s{seed}] source {src_acc:.2f}%")
        for kind, path, model in (("spike_max", s_path, build_converted(src, cfg)),
                                  ("gated_maxpool_rueckauer2017", g_path,
                                   build_gated(src, cfg, a.variant))):
            if path.exists():
                continue
            set_seed(seed)
            r = evaluate_four_metrics(model.to(dev), cfg, dev)
            r.update(source_ann_accuracy=src_acc, conversion_loss_pp=src_acc - r["accuracy"],
                     input_encoding="direct", pooling=kind, source_checkpoint=str(ck))
            if kind != "spike_max":
                r.update(tag=f"qcfs_direct_gated_T{T}_s{seed}", gate_variant=a.variant,
                         gate_impl="tier2/gated.py")
            else:
                r.update(tag=f"qcfs_direct_T{T}_s{seed}", pathway="qcfs_direct")
            print(f"[T{T} s{seed}] {kind}: {r['accuracy']:.2f}%  (loss {r['conversion_loss_pp']:+.2f} pp)")
            save_json(path, r)


def job_avgpool(a):
    """Pooling ablation on the shallow backbone: QCFS sources trained with average
    pooling, converted with average pooling, evaluated under both codes at L = T."""
    maybe_fake(a)
    log_env(a.out_dir, "avgpool", a)
    orig_build = sengine.build_model

    def build_avg(cfg):
        if cfg.pathway != "qcfs":
            return orig_build(cfg)
        return AvgPoolQCFSSourceANN(cfg, arch_for(cfg.dataset))

    sengine.build_model = build_avg
    try:
        for ds in a.datasets:
            for T in a.Ts:
                for seed in a.seeds:
                    out = Path(a.out_dir) / ds
                    r_path = out / f"avgpool_qcfs_T{T}_s{seed}.json"
                    d_path = out / f"avgpool_qcfs_direct_T{T}_s{seed}.json"
                    if r_path.exists() and d_path.exists():
                        print(f"[{ds} T{T} s{seed}] done -- skipping")
                        continue
                    cfg = base_cfg(ds, pathway="qcfs", T=T, seed=seed, epochs=a.epochs,
                                   qcfs_levels=T, encoding="rate", out_dir=str(out),
                                   ckpt_dir=str(Path(a.ckpt_dir) / ds), data_root=a.data_root)
                    print(f"\n### avgpool {ds} T={T} s={seed}")
                    drive = str(Path(a.drive_ckpt_dir) / ds) if a.drive_ckpt_dir else None
                    with DriveMirror(cfg.ckpt_dir, drive, a.mirror_interval):
                        ckpt, history = train_one(cfg)
                    dev = device_of(cfg)
                    st = torch.load(ckpt, map_location=dev, weights_only=False)
                    set_seed(seed)
                    src = AvgPoolQCFSSourceANN(cfg, arch_for(ds)).to(dev)
                    src.load_state_dict(st["model"])
                    _, tl = sdata.get_loaders(cfg)
                    src_acc = quick_accuracy(src, tl, cfg, dev)
                    print(f"[avgpool {ds} T{T} s{seed}] source {src_acc:.2f}%")
                    for enc, path in (("rate", r_path), ("direct", d_path)):
                        c2 = dataclasses.replace(cfg, encoding=enc)
                        set_seed(seed)
                        snn = AvgPoolConvertedSNN(src, c2).to(dev)
                        r = evaluate_four_metrics(snn, c2, dev)
                        r.update(tag=path.stem, dataset=ds, pooling="average",
                                 source_ann_accuracy=src_acc,
                                 conversion_loss_pp=src_acc - r["accuracy"],
                                 input_encoding=enc, qcfs_lambdas=list(snn.lams),
                                 energy_comparable=False,
                                 energy_note="avg-pooled conv2 input is booked as MAC residue; "
                                             "energy fields are a pessimistic bound")
                        if enc == "rate":
                            r["history"] = history
                        print(f"[avgpool {ds} T{T} s{seed}/{enc}] {r['accuracy']:.2f}% "
                              f"(loss {r['conversion_loss_pp']:+.2f} pp)")
                        save_json(path, r)
    finally:
        sengine.build_model = orig_build


def job_stbp_direct(a):
    """Direct training with direct-coded input, to remove the encoding confound from
    the paradigm comparison. Same protocol as the published grid otherwise."""
    import run as runmod
    maybe_fake(a)
    log_env(a.out_dir, "stbp-direct", a)
    for ds in a.datasets:
        for T in a.Ts:
            for seed in a.seeds:
                cfg = base_cfg(ds, pathway="stbp", T=T, seed=seed, epochs=a.epochs,
                               encoding="direct", out_dir=str(Path(a.out_dir) / ds),
                               ckpt_dir=str(Path(a.ckpt_dir) / ds), data_root=a.data_root)
                drive = str(Path(a.drive_ckpt_dir) / ds) if a.drive_ckpt_dir else None
                with DriveMirror(cfg.ckpt_dir, drive, a.mirror_interval):
                    runmod.run_config(cfg, skip_if_done=True)


def job_windows(a):
    """Longer windows on the L = 8 sources (Section 6.2), with the records kept."""
    maybe_fake(a)
    log_env(a.out_dir, "windows", a)
    for ds in a.datasets:
        for seed in a.seeds:
            ck = Path(a.ckpt_root) / ds / f"qcfs_T{a.L}_s{seed}.pt"
            if not ck.exists():
                print(f"[{ds} s{seed}] missing {ck} -- skipped")
                continue
            scfg = base_cfg(ds, pathway="qcfs", T=a.L, seed=seed, qcfs_levels=a.L,
                            data_root=a.data_root, amp=False)
            dev = device_of(scfg)
            st = torch.load(ck, map_location=dev, weights_only=False)
            src = build_model(scfg).to(dev)
            src.load_state_dict(st["model"])
            src_acc = None
            for T in a.Ts:
                for enc in a.encodings:
                    path = Path(a.out_dir) / ds / f"qcfs_L{a.L}_T{T}_{enc}_s{seed}.json"
                    if path.exists():
                        continue
                    if src_acc is None:
                        _, tl = sdata.get_loaders(scfg)
                        src_acc = quick_accuracy(src, tl, scfg, dev)
                    c = dataclasses.replace(scfg, T=T, encoding=enc)
                    set_seed(seed)
                    r = lean_eval(build_converted(src, c).to(dev), c, dev)   # dispatches to the VGG-11 converter on CIFAR
                    r.update(tag=path.stem, dataset=ds, L=a.L, T=T, seed=seed, encoding=enc,
                             source_ann_accuracy=src_acc, conversion_loss_pp=src_acc - r["accuracy"],
                             pooling="spike_max", source_checkpoint=str(ck),
                             device=str(dev))
                    print(f"[{ds} L{a.L} T{T} {enc} s{seed}] {r['accuracy']:.2f}% (source {src_acc:.2f})")
                    save_json(path, r)


def job_qcfs_train(a):
    """Tier 3: extra QCFS sources at L = T, trained exactly as the published grid trained them
    (run.py, the dataset's batch size, 64 epochs on the MNIST family and 120 on CIFAR)."""
    import run as runmod                     # the published driver: train + evaluate + save
    maybe_fake(a)
    log_env(a.out_dir, "qcfs-train", a)
    for ds in a.datasets:
        epochs = a.epochs or (120 if ds in CIFAR else 64)
        for L in a.Ls:
            for seed in a.seeds:
                cfg = base_cfg(ds, pathway="qcfs", T=L, seed=seed, epochs=epochs, qcfs_levels=L,
                               encoding="rate", out_dir=str(Path(a.out_dir) / ds),
                               ckpt_dir=str(Path(a.ckpt_dir) / ds), data_root=a.data_root)
                print(f"\n### {ds} {cfg.tag}  epochs={epochs}  batch={cfg.batch_size}")
                runmod.run_config(cfg, skip_if_done=True)


def job_poolmix(a):
    """Tier 3 pooling-stage dose test on VGG-11: the deepest k of the five pooling stages are max
    pooling and the rest average pooling (tier2/poolmix.py). Each source, trained at L = T, is
    converted at T and evaluated under spike max pooling and under the gated rule, direct input.
    With --src-ckpt-dir it evaluates existing sources instead of training (k = 5: the standard
    VGG-11 sources of the CIFAR-10 L x T run)."""
    from tier2.poolmix import MixPoolQCFSSource, MixPoolConvertedSNN, kinds_last_k
    maybe_fake(a)
    log_env(a.out_dir, "poolmix", a)
    orig_build = sengine.build_model
    for k in a.ks:
        kinds = kinds_last_k(k)

        def build_mix(cfg, kinds=kinds):
            if cfg.pathway != "qcfs":
                return orig_build(cfg)
            return MixPoolQCFSSource(cfg, arch_for(cfg.dataset), kinds)

        for seed in a.seeds:
            out = Path(a.out_dir)
            paths = {rule: out / f"poolmix_k{k}_{rule}_T{a.T}_s{seed}.json" for rule in ("spike", "gated")}
            if all(p.exists() for p in paths.values()):
                print(f"[k{k} s{seed}] done -- skipping")
                continue
            history = None
            if a.src_ckpt_dir:
                ck = Path(a.src_ckpt_dir) / f"qcfs_T{a.T}_s{seed}.pt"
                if not ck.exists():
                    print(f"[k{k} s{seed}] missing {ck} -- skipped")
                    continue
            else:
                tcfg = base_cfg(a.dataset, pathway="qcfs", T=a.T, seed=seed, epochs=a.epochs,
                                qcfs_levels=a.T, encoding="direct", out_dir=str(out),
                                ckpt_dir=str(Path(a.ckpt_dir) / f"k{k}"), data_root=a.data_root)
                print(f"\n### poolmix k={k} ({''.join(kinds)}) T={a.T} s={seed}")
                sengine.build_model = build_mix
                try:
                    ck, history = train_one(tcfg)
                finally:
                    sengine.build_model = orig_build
            cfg = base_cfg(a.dataset, pathway="qcfs", T=a.T, seed=seed, qcfs_levels=a.T,
                           encoding="direct", data_root=a.data_root)
            dev = device_of(cfg)
            st = torch.load(ck, map_location=dev, weights_only=False)
            if st["epoch"] + 1 < st["cfg"]["epochs"]:
                print(f"[k{k} s{seed}] checkpoint is from an INCOMPLETE run -- skipped")
                continue
            set_seed(seed)
            src = MixPoolQCFSSource(cfg, arch_for(a.dataset), kinds).to(dev)
            src.load_state_dict(st["model"])
            _, tl = sdata.get_loaders(cfg)
            src_acc = quick_accuracy(src, tl, cfg, dev)
            print(f"[k{k} s{seed}] source {src_acc:.2f}%")
            for rule, path in paths.items():
                if path.exists():
                    continue
                set_seed(seed)
                snn = MixPoolConvertedSNN(src, cfg, kinds, rule).to(dev)
                r = lean_eval(snn, cfg, dev)
                r.update(tag=path.stem, dataset=a.dataset, L=a.T, T=a.T, seed=seed, encoding="direct",
                         k_max_stages=k, pool_kinds="".join(kinds), rule=rule,
                         source_ann_accuracy=src_acc, conversion_loss_pp=src_acc - r["accuracy"],
                         source_checkpoint=str(ck), energy_comparable=(k == len(kinds)),
                         device=str(dev))
                if history is not None and rule == "spike":
                    r["history"] = history
                print(f"[k{k} s{seed} {rule}] {r['accuracy']:.2f}%  (loss {r['conversion_loss_pp']:+.2f} pp)")
                save_json(path, r)


# ----------------------------------------------------------------- CLI
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="job", required=True)

    def common(p, out_default):
        p.add_argument("--out-dir", default=out_default)
        p.add_argument("--data-root", default="./data")
        p.add_argument("--fake-data", action="store_true", help=argparse.SUPPRESS)
        p.add_argument("--allow-cpu", action="store_true", help=argparse.SUPPRESS)

    def ckpts(p, default):
        p.add_argument("--ckpt-dir", default=default, help="LOCAL checkpoint folder")
        p.add_argument("--drive-ckpt-dir", default=None, help="mirror checkpoints here (Colab: on Drive)")
        p.add_argument("--mirror-interval", type=int, default=600, help="seconds between Drive syncs")

    p = sub.add_parser("cifar-train")
    common(p, "results_v1_1/cifar10_l4")
    ckpts(p, "checkpoints_v1_1/cifar10")
    p.add_argument("--dataset", default="cifar10", choices=list(CIFAR))
    p.add_argument("--runs", nargs="+", required=True, help="pathway:T:seed, e.g. stbp:16:456 qcfs:2:789")
    p.add_argument("--epochs", type=int, default=120)
    p.set_defaults(fn=job_cifar_train)

    p = sub.add_parser("gated-eval")
    common(p, "results_v1_1/cifar10_l4")
    p.add_argument("--dataset", default="cifar10")
    p.add_argument("--nets", nargs="+", required=True, help="T:seed, e.g. 2:42 4:456")
    p.add_argument("--src-ckpt-dir", required=True)
    p.add_argument("--variant", default="after")
    p.set_defaults(fn=job_gated_eval)

    p = sub.add_parser("avgpool")
    common(p, "results_v1_1/avgpool")
    ckpts(p, "checkpoints_v1_1/avgpool")
    p.add_argument("--datasets", nargs="+", default=["mnist", "fmnist", "kmnist"])
    p.add_argument("--Ts", type=int, nargs="+", default=[2, 4, 8])
    p.add_argument("--seeds", type=int, nargs="+", default=SEEDS5)
    p.add_argument("--epochs", type=int, default=64)
    p.set_defaults(fn=job_avgpool)

    p = sub.add_parser("stbp-direct")
    common(p, "results_v1_1/stbp_direct")
    ckpts(p, "checkpoints_v1_1/stbp_direct")
    p.add_argument("--datasets", nargs="+", default=["mnist", "fmnist", "kmnist"])
    p.add_argument("--Ts", type=int, nargs="+", default=[8])
    p.add_argument("--seeds", type=int, nargs="+", default=SEEDS5)
    p.add_argument("--epochs", type=int, default=64)
    p.set_defaults(fn=job_stbp_direct)

    p = sub.add_parser("qcfs-train")
    common(p, "results_tier3/sources")
    ckpts(p, "checkpoints_tier3/sources")
    p.add_argument("--datasets", nargs="+", default=["fmnist"])
    p.add_argument("--Ls", type=int, nargs="+", default=[2, 4, 8])
    p.add_argument("--seeds", type=int, nargs="+", required=True)
    p.add_argument("--epochs", type=int, default=None, help="default: 64 on the MNIST family, 120 on CIFAR")
    p.set_defaults(fn=job_qcfs_train)

    p = sub.add_parser("poolmix")
    common(p, "results_tier3/poolmix")
    ckpts(p, "checkpoints_tier3/poolmix")
    p.add_argument("--dataset", default="cifar10", choices=list(CIFAR))
    p.add_argument("--ks", type=int, nargs="+", default=[0, 1, 3])
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 789])
    p.add_argument("--T", type=int, default=8)
    p.add_argument("--epochs", type=int, default=120)
    p.add_argument("--src-ckpt-dir", default=None, help="evaluate existing VGG-11 sources instead of training")
    p.set_defaults(fn=job_poolmix)

    p = sub.add_parser("windows")
    common(p, "results_v1_1/windows")
    p.add_argument("--ckpt-root", required=True, help="folder holding mnist/ fmnist/ kmnist/ sources")
    p.add_argument("--datasets", nargs="+", default=["mnist", "fmnist", "kmnist"])
    p.add_argument("--L", type=int, default=8)
    p.add_argument("--Ts", type=int, nargs="+", default=[16, 32, 64])
    p.add_argument("--seeds", type=int, nargs="+", default=SEEDS5)
    p.add_argument("--encodings", nargs="+", default=["direct", "rate"])
    p.set_defaults(fn=job_windows)

    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
