# -*- coding: utf-8 -*-
"""Check the released trained weights against docs/weights/weights_manifest.jsonl and the per-run records.

For every released network this checks the SHA-256 of its file, that it loads with
torch.load(weights_only=True), that training finished, and, where the manifest says the network was
matched by its history, that the training history stored in the file is identical, epoch by epoch,
to the history in its per-run record (and, for QCFS sources, that the learned clipping thresholds
equal the record's qcfs_lambdas).

Usage, from the repository root (the v1.1 checkout):
    python tier2/weights/check_weights.py MR604_v1.1_weights_mnist_family.zip MR604_v1.1_weights_cifar10.zip ...
or, after unzipping the assets into one folder:
    python tier2/weights/check_weights.py path/to/folder
Exit status 0 means every network present in the given assets passed.
"""
import hashlib, io, json, os, sys, zipfile
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
MAN = os.path.join(ROOT, 'docs', 'weights', 'weights_manifest.jsonl')


def sources(args):
    """file path inside the assets ('weights/...') -> callable returning the bytes"""
    found = {}
    for a in args:
        if os.path.isdir(a):
            for dp, _, fs in os.walk(a):
                for f in fs:
                    p = os.path.join(dp, f)
                    rel = os.path.relpath(p, a).replace(os.sep, '/')
                    if '/weights/' in '/' + rel:
                        rel = rel[rel.index('weights/'):]
                    found[rel] = (lambda p=p: open(p, 'rb').read())
        elif zipfile.is_zipfile(a):
            zf = zipfile.ZipFile(a)
            for n in zf.namelist():
                if n.startswith('weights/') and n.endswith('.pt'):
                    found[n] = (lambda zf=zf, n=n: zf.read(n))
        else:
            sys.exit(f'not a folder or zip file: {a}')
    return found


def same_history(h_ck, h_rec):
    if len(h_ck) != len(h_rec):
        return False
    for a, b in zip(h_ck, h_rec):
        for k in ('train_loss', 'train_acc', 'test_acc', 'lr'):
            x, y = a.get(k), b.get(k)
            if (x is None) != (y is None) or (x is not None and abs(x - y) > 1e-9 * max(1.0, abs(x))):
                return False
    return True


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    have = sources(sys.argv[1:])
    rows = [json.loads(l) for l in open(MAN, encoding='utf-8')]
    rel = [r for r in rows if r['status'] == 'released']
    n_ok = n_bad = n_absent = 0
    for r in rel:
        get = have.get(r['file'])
        if get is None:
            n_absent += 1
            continue
        data = get()
        problems = []
        if hashlib.sha256(data).hexdigest() != r['sha256']:
            problems.append('sha256 differs')
        ck = torch.load(io.BytesIO(data), map_location='cpu', weights_only=True)
        cfg, hist = ck.get('cfg') or {}, ck.get('history') or []
        if not (ck.get('epoch') is not None and cfg.get('epochs') and ck['epoch'] + 1 == cfg['epochs'] and len(hist) == cfg['epochs']):
            problems.append('training not finished')
        if r['check'].startswith('history'):
            with open(os.path.join(ROOT, r['record']), encoding='utf-8') as f:
                rec = json.load(f)
            if not same_history(hist, rec.get('history') or []):
                problems.append('history differs from ' + r['record'])
            if r['check'] == 'history+thresholds':
                lam = [float(ck['model'][k].flatten()[0]) for k in ck['model'] if k.endswith('.lam')]
                want = rec.get('qcfs_lambdas') or []
                if len(lam) != len(want) or any(abs(a - b) > 1e-5 * max(1.0, abs(b)) for a, b in zip(lam, want)):
                    problems.append('clipping thresholds differ from ' + r['record'])
        if problems:
            n_bad += 1
            print(f"FAIL {r['file']}: {'; '.join(problems)}")
        else:
            n_ok += 1
    print(f'{n_ok} passed, {n_bad} failed, {n_absent} of the {len(rel)} released networks not in the given assets')
    sys.exit(1 if n_bad else 0)


if __name__ == '__main__':
    main()
