"""Keep checkpoints on fast local disk and mirror them to Google Drive safely.

Why: snnbench.engine.train_one saves a checkpoint every epoch straight into
ckpt_dir. When ckpt_dir is the Drive mount and the Colab VM is recycled before the
Drive client has uploaded the file, Drive keeps a zero-byte file -- which is how
24 of the 48 CIFAR checkpoints of the first grid were lost.

What this does instead:
  * training writes to a LOCAL ckpt_dir;
  * a background thread copies every checkpoint that has changed to Drive, but only
    after torch.load() has succeeded on the local file (so a file caught half-way
    through torch.save is never copied), via <name>.part and an atomic rename;
  * on start, any checkpoint that exists on Drive but not locally is copied back
    (after the same load check), so train_one resumes after a disconnect;
  * at the end it does a final sync.
Call google.colab.drive.flush_and_unmount() in the notebook when a job finishes:
that is what forces the Drive client to finish uploading.
"""
import os
import shutil
import threading
import time
from pathlib import Path

import torch


def _loads(path):
    try:
        torch.load(path, map_location="cpu", weights_only=False)
        return True
    except Exception:
        return False


def _copy_verified(src, dst):
    src, dst = Path(src), Path(dst)
    if src.stat().st_size == 0 or not _loads(src):
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    part = dst.with_name(dst.name + ".part")
    shutil.copyfile(src, part)
    if part.stat().st_size != src.stat().st_size:
        part.unlink(missing_ok=True)
        return False
    os.replace(part, dst)
    return True


class DriveMirror:
    def __init__(self, local_dir, drive_dir, interval_s=600, pattern="*.pt", log=print):
        self.local = Path(local_dir)
        self.drive = Path(drive_dir) if drive_dir else None
        self.interval = interval_s
        self.pattern = pattern
        self.log = log
        self._seen = {}
        self._stop = threading.Event()
        self._t = None

    def restore(self):
        """Drive -> local for anything missing locally."""
        self.local.mkdir(parents=True, exist_ok=True)
        if not self.drive or not self.drive.exists():
            return
        for f in sorted(self.drive.glob(self.pattern)):
            dst = self.local / f.name
            if dst.exists():
                continue
            if f.stat().st_size == 0:
                self.log(f"[mirror] {f.name} on Drive is ZERO BYTES -- ignored, will retrain")
                continue
            if _copy_verified(f, dst):
                try:                      # same mtime as the Drive copy, so sync() skips it
                    st = f.stat()
                    os.utime(dst, (st.st_atime, st.st_mtime))
                except OSError:
                    pass
                self.log(f"[mirror] restored {f.name} from Drive")
            else:
                self.log(f"[mirror] {f.name} on Drive does not load -- ignored")

    def sync(self):
        if not self.drive:
            return
        for f in sorted(self.local.glob(self.pattern)):
            m = f.stat().st_mtime
            if self._seen.get(f.name) == m:
                continue
            dst = self.drive / f.name
            if dst.exists():
                d = dst.stat()
                if d.st_size == f.stat().st_size and d.st_mtime >= m - 1:
                    self._seen[f.name] = m        # Drive already holds this version
                    continue
            if _copy_verified(f, dst):
                self._seen[f.name] = m
                self.log(f"[mirror] {f.name} -> Drive ({f.stat().st_size/1e6:.1f} MB)")

    def _loop(self):
        while not self._stop.wait(self.interval):
            try:
                self.sync()
            except Exception as e:          # never let the mirror kill a training run
                self.log(f"[mirror] sync skipped: {type(e).__name__}: {e}")

    def __enter__(self):
        self.restore()
        if self.drive:
            self._t = threading.Thread(target=self._loop, daemon=True)
            self._t.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        if self._t:
            self._t.join(timeout=5)
        try:
            self.sync()
        except Exception as e:
            self.log(f"[mirror] final sync failed: {type(e).__name__}: {e}")
        return False
