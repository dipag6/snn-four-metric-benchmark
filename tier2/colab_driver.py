"""Unattended driver for the tier 2 Colab runs. Nothing is written to Google Drive.

In a Colab notebook, after the kit zip has been unpacked to /content/kit:

    %run /content/kit/tier2/colab_driver.py A      # CIFAR on the L4 (jobs A, B, C)
    %run /content/kit/tier2/colab_driver.py B      # MNIST family (jobs D, E)

* Code: the published v1.0 tag cloned from GitHub, plus this kit's tier2/ folder.
* Results and checkpoints: the Colab disk only (/content/out, /content/ckpt_local).
* After every step the whole of /content/out is zipped on the Colab disk
  (/content/results_v1_1_<A|B>_<step>.zip, plus a copy named ..._LATEST.zip). Only the final
  zip is downloaded automatically: Chrome holds a second automatic download behind an
  "allow multiple downloads" prompt, so intermediate zips are fetched from the Files panel.
  Set MR604_AUTODL=1 to download after every step instead.
* Driver A mounts Drive only to READ the old CIFAR checkpoints used by job B.
* Restart after a recycle: upload the newest results zip to /content/ under a name starting
  with "restore" (restore.zip, restore_A.zip, ...) and run the same line again; finished
  steps are skipped.
* MR604_NODRIVE=1 skips the Drive mount (jobs B1 and B3 are then left out).
Set MR604_DRY=1 to print the steps without running them.
"""
import json
import os
import re
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

WHICH = (sys.argv[1] if len(sys.argv) > 1 else "A").upper()
DRY = bool(os.environ.get("MR604_DRY"))
AUTODL = os.environ.get("MR604_AUTODL") == "1"
NODRIVE = os.environ.get("MR604_NODRIVE") == "1"
ONLY = [t for t in os.environ.get("MR604_ONLY", "").split(",") if t]   # run only these steps
LABEL = os.environ.get("MR604_LABEL", WHICH)                           # used in zip names
KIT = Path("/content/kit")
REPO = Path("/content/snn")
OUT = Path("/content/out")
RES = OUT / "results_v1_1"
CK = Path("/content/ckpt_local")
LOGS = OUT / "logs"
for p in (RES, CK, LOGS):
    p.mkdir(parents=True, exist_ok=True)

NOISE = ("FutureWarning", "torch.cuda.amp.autocast(", "torch.cuda.amp.GradScaler(")
# tqdm progress-bar refreshes (the engine passes disable= explicitly, so TQDM_DISABLE does not
# reach the training bar); the engine prints its own one-line summary per epoch instead
TQDM_RE = re.compile(r"\d+/\d+ \[\d|it/s|s/it")


def sh(cmd, log=None, cwd=None):
    print(f"\n$ {cmd}", flush=True)
    if DRY:
        return 0
    env = dict(os.environ, TQDM_DISABLE="1", TQDM_MININTERVAL="60", PYTHONUNBUFFERED="1")
    lf = open(log, "a") if log else None
    p = subprocess.Popen(cmd, shell=True, cwd=cwd, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True, env=env)
    for line in p.stdout:
        if TQDM_RE.search(line):
            continue
        if lf:
            lf.write(line)
            lf.flush()
        if not any(n in line for n in NOISE):
            print(line, end="", flush=True)
    p.wait()
    if lf:
        lf.close()
    return p.returncode


def status(msg):
    with open(OUT / f"status_{WHICH}.txt", "a") as f:
        f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} UTC  {msg}\n")


def save(tag, download=False):
    z = shutil.make_archive(f"/content/results_v1_1_{LABEL}_{tag}", "zip", OUT)
    shutil.copyfile(z, f"/content/results_v1_1_{LABEL}_LATEST.zip")
    print(f"[save] {os.path.basename(z)} ({os.path.getsize(z)//1024} KB)", flush=True)
    if DRY or not (download or AUTODL):
        return
    try:
        from google.colab import files
        files.download(z)
    except Exception as e:                       # never stop the queue over a download
        print(f"[save] download not triggered: {type(e).__name__}: {e}", flush=True)


# 0. restore results from an earlier session, if provided
import glob as _glob
for _r in sorted(_glob.glob("/content/restore*.zip"), key=os.path.getmtime):
    with zipfile.ZipFile(_r) as z:
        z.extractall(OUT)
    print(f"[restore] {_r} unpacked into /content/out", flush=True)

# 1. GPU
GPU_TAG = "l4"
if not DRY:
    import torch
    name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NONE"
    print("GPU:", name, flush=True)
    if not torch.cuda.is_available():
        raise SystemExit("No GPU: Runtime > Change runtime type > L4 GPU")
    if "L4" not in name:
        print("*** WARNING: not an L4 ***", flush=True)
    GPU_TAG = next((t.lower() for t in ("L4", "T4", "A100", "H100", "G4", "RTX") if t in name), "gpu")

# 2. old checkpoints (driver A only; read-only use of Drive)
OLD10 = OLD100 = ""
if WHICH == "A" and not DRY and not NODRIVE:
    try:
        if not os.path.isdir("/content/drive/MyDrive"):
            from google.colab import drive
            drive.mount("/content/drive")
        OLD10 = "/content/drive/MyDrive/MR604/ckpt_cifar10"
        OLD100 = "/content/drive/MyDrive/MR604/ckpt_cifar100"
        for p in (OLD10, OLD100):
            print(f"{p:50s}", "OK" if os.path.isdir(p) else "MISSING", flush=True)
        OLD10 = OLD10 if os.path.isdir(OLD10) else ""
        OLD100 = OLD100 if os.path.isdir(OLD100) else ""
    except Exception as e:                       # never stop the queue over the mount
        print(f"[drive] not mounted ({type(e).__name__}: {e}); jobs B1 and B3 are left out", flush=True)
        OLD10 = OLD100 = ""

# 3. code
if not (REPO / "run.py").exists():
    sh(f"git clone --quiet --branch v1.0 --depth 1 https://github.com/dipag6/snn-four-metric-benchmark {REPO}")
sh("pip install -q spikingjelly")
if not DRY:
    shutil.copytree(KIT / "tier2", REPO / "tier2", dirs_exist_ok=True)
sh("git describe --tags", cwd=REPO)
sh(f"python run.py verify --dataset {'cifar10' if WHICH == 'A' else 'mnist'}", cwd=REPO)

# 4. the queue
J = "python tier2/jobs.py"
D = "--data-root /content/data"
steps = []
if WHICH == "A":
    steps.append(("jobA", f"{J} cifar-train --dataset cifar10 --runs qcfs:2:789 qcfs:8:1337 "
                          f"--out-dir {RES}/cifar10_l4_retrained --ckpt-dir {CK}/cifar10 {D}"))
    if OLD10 or DRY:
        steps.append(("jobB1", f"{J} gated-eval --dataset cifar10 --nets 2:42 4:42 4:456 4:789 "
                               f"--src-ckpt-dir {OLD10 or 'OLD10'} --out-dir {RES}/cifar10_l4_gate_check {D} ; "
                               f"python tier2/compare_gated.py --ours {RES}/cifar10_l4_gate_check "
                               f"--published results/cifar10_l4"))
    steps.append(("jobB2", f"{J} gated-eval --dataset cifar10 --nets 2:789 8:1337 --src-ckpt-dir {CK}/cifar10 "
                           f"--out-dir {RES}/cifar10_l4_retrained {D}"))
    if OLD100 or DRY:
        steps.append(("jobB3", f"{J} gated-eval --dataset cifar100 --nets 2:42 2:123 2:789 8:42 8:123 "
                               f"--src-ckpt-dir {OLD100 or 'OLD100'} --out-dir {RES}/cifar100_l4_gated {D} ; "
                               f"python tier2/compare_gated.py --ours {RES}/cifar100_l4_gated "
                               f"--published results/cifar100_l4"))
    for T in (16, 8, 4):
        for s in (456, 1337):
            steps.append((f"jobC_T{T}_s{s}", f"{J} cifar-train --dataset cifar10 --runs stbp:{T}:{s} "
                                             f"--out-dir {RES}/cifar10_{GPU_TAG}_stbp_seeds --ckpt-dir {CK}/cifar10 {D}"))
else:
    for ds in ("mnist", "fmnist", "kmnist"):
        steps.append((f"jobD_{ds}", f"{J} avgpool --datasets {ds} --out-dir {RES}/avgpool "
                                    f"--ckpt-dir {CK}/avgpool {D}"))
    for ds in ("mnist", "fmnist", "kmnist"):
        steps.append((f"jobE_{ds}", f"{J} stbp-direct --datasets {ds} --Ts 8 --out-dir {RES}/stbp_direct "
                                    f"--ckpt-dir {CK}/stbp_direct {D}"))

if ONLY:
    steps = [(t, c) for t, c in steps if t in ONLY]
done_file = OUT / f"steps_done_{WHICH}.json"
done = json.load(open(done_file)) if done_file.exists() else []
print(f"\nqueue {WHICH}: {[t for t, _ in steps]}\nalready done: {done}", flush=True)
for tag, cmd in steps:
    if tag in done:
        print(f"[skip] {tag}", flush=True)
        continue
    t0 = time.time()
    status(f"start {tag}")
    print(f"\n==================== {tag}  start {time.strftime('%H:%M:%S')} UTC ====================", flush=True)
    rc = sh(cmd, log=LOGS / f"{WHICH}_{tag}.log", cwd=REPO)
    print(f"==================== {tag}  exit {rc}  {(time.time() - t0) / 60:.1f} min ====================",
          flush=True)
    status(f"exit {rc} {tag} after {(time.time() - t0) / 60:.1f} min")
    if rc == 0:
        done.append(tag)
        json.dump(done, open(done_file, "w"))
    else:
        print(f"*** {tag} returned {rc}: kept in the queue for the next run of this driver ***", flush=True)
    save(tag)
status(f"ALL STEPS FINISHED: done {done}")
save("FINAL", download=True)
print(f"\nALL STEPS FINISHED ({WHICH}): done {done}", flush=True)
