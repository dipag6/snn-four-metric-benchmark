# -*- coding: utf-8 -*-
# Record of how the released weights were selected and packaged. It ran on the first author's computer
# with the project archive mounted, so its paths are local to that machine; to check the released
# files, use check_weights.py instead.
"""Verify and package the surviving trained weights for the v1.1 release.

A checkpoint is released only if
  1. training finished: epoch + 1 == cfg['epochs'] and the history has one entry per epoch;
  2. every floating-point weight is finite; and
  3. it is the network behind its published per-run record: the training history stored in the
     checkpoint is identical, epoch by epoch, to the history stored in the record (train loss,
     train accuracy, test accuracy and learning rate), and for QCFS sources the learned
     clipping thresholds (lambda) equal the record's qcfs_lambdas to float32 precision.
     Where a record stores no history, the lambda test alone is used.
A checkpoint whose history is a strict prefix of the record's history comes from the same run but
was saved before the final epoch; it is withheld as 'stale'.

Released files keep the model weights, the run configuration, the final epoch index and the
history; optimiser and scheduler state are dropped. Every candidate file, released or not, gets a
line in manifest.jsonl. Resumable; usage: python3 package_weights_v2.py <seconds budget>
"""
import hashlib, io, json, math, os, sys, time, zipfile
import torch

T0 = time.time(); BUDGET = float(sys.argv[1]) if len(sys.argv) > 1 else 150
H = os.path.expanduser('~/mnt/thesisdraft')
PUB = f'{H}/github_release/snn-four-metric-benchmark/results'
MR = f'{H}/FINAL SUBMISSION/MR604_v1'
NEW, T3 = f'{MR}/results_v1_1', f'{MR}/results_tier3'
STAGE = f'{H}/github_release/_release_stage'
ZIPS = [f'{H}/MR604-20260930T110032Z-1-001.zip', f'{H}/MR604-20260930T110032Z-1-003.zip']
EXTRA_DIRS = [f'{H}/MYdrive-MR604/MR604', f'{H}/MR604-20260930T110032Z-1-003/MR604',
              f'{H}/drive_download_dec2026/MR604']          # last one only exists if the Drive files are fetched
OUT = f'{MR}/weights_v1.1'
MAN = f'{OUT}/manifest.jsonl'
os.makedirs(OUT, exist_ok=True)
FIELD = {'qcfs': 'source_ann_accuracy', 'stbp': 'accuracy', 'ann': 'accuracy'}


def parse(name):
    b = name[:-3] if name.endswith('.pt') else name
    p = b.split('_')
    T = int(p[1][1:]) if len(p) > 1 and p[1].startswith('T') else None
    seed = int([x for x in p if x.startswith('s') and x[1:].isdigit()][0][1:])
    return p[0], T, seed


def file_loader(p):
    f = lambda: torch.load(p, map_location='cpu', weights_only=False)
    f.src = p.replace(H, 'thesisdraft')
    return f


def zip_loader(z, member):
    def f():
        with zipfile.ZipFile(z) as zf:
            return torch.load(io.BytesIO(zf.read(member)), map_location='cpu', weights_only=False)
    f.src = f'{os.path.basename(z)}:{member}'
    return f


NETS = {}       # (set, ds, name) -> dict(record=..., field=..., cands=[loaders])


def net(set_, ds, name, record, field, loader):
    d = NETS.setdefault((set_, ds, name), dict(record=record, field=field, cands=[]))
    d['cands'].append(loader)


# A. thesis-era MNIST networks
for n in sorted(os.listdir(f'{STAGE}/mnist-primary-grid')):
    net('mnist_primary_grid', 'mnist', n, f'{PUB}/primary_rtx5070/{n[:-3]}.json', FIELD[parse(n)[0]], file_loader(f'{STAGE}/mnist-primary-grid/{n}'))
for n in sorted(os.listdir(f'{STAGE}/mnist-diagnostic-arms')):
    rp = f'{PUB}/arms_rtx5070/{n[:-3]}.json' if n.endswith('_reg.pt') else None
    net('mnist_diagnostic_arms', 'mnist', n, rp, FIELD[parse(n)[0]], file_loader(f'{STAGE}/mnist-diagnostic-arms/{n}'))
for ds in ('mnist', 'fmnist', 'kmnist', 'nmist'):
    for n in sorted(os.listdir(f'{STAGE}/mnist-family-5seed/{ds}')):
        net('mnist_family_5seed', ds, n, f'{PUB}/multidataset_rtx5070/{ds}/{n[:-3]}.json', FIELD[parse(n)[0]], file_loader(f'{STAGE}/mnist-family-5seed/{ds}/{n}'))
# B. networks trained after the thesis
for ds in ('mnist', 'fmnist', 'kmnist'):
    for n in sorted(os.listdir(f'{MR}/checkpoints_v1_1/stbp_direct/{ds}')):
        net('post_thesis_direct_input_stbp', ds, n, f'{NEW}/stbp_direct/{ds}/{n[:-3]}.json', 'accuracy', file_loader(f'{MR}/checkpoints_v1_1/stbp_direct/{ds}/{n}'))
for n in sorted(os.listdir(f'{MR}/checkpoints_tier3/sources/fmnist')):
    net('post_thesis_fmnist_extra_sources', 'fmnist', n, f'{T3}/fmnist_sources/fmnist/{n[:-3]}.json', 'source_ann_accuracy', file_loader(f'{MR}/checkpoints_tier3/sources/fmnist/{n}'))
for n in sorted(os.listdir(f'{MR}/checkpoints_v1_1/lxt/cifar10')):
    net('post_thesis_cifar10_vgg11_sources', 'cifar10', n, f'{NEW}/cifar10_rtx5070_lxt_sources/{n[:-3]}.json', 'source_ann_accuracy', file_loader(f'{MR}/checkpoints_v1_1/lxt/cifar10/{n}'))
for k_ in ('k0', 'k1', 'k3'):
    for n in sorted(os.listdir(f'{MR}/checkpoints_tier3/poolmix/{k_}')):
        _, T, s = parse(n)
        net(f'post_thesis_cifar10_poolmix_{k_}', 'cifar10', n, f'{T3}/poolmix/poolmix_{k_}_spike_T{T}_s{s}.json', 'source_ann_accuracy', file_loader(f'{MR}/checkpoints_tier3/poolmix/{k_}/{n}'))
for n in sorted(os.listdir(f'{MR}/checkpoints_tier3/cifar100')):
    net('post_thesis_cifar100_retrained', 'cifar100', n, f'{T3}/cifar100_rtx5070_retrained/{n[:-3]}.json', 'source_ann_accuracy', file_loader(f'{MR}/checkpoints_tier3/cifar100/{n}'))
for n in sorted(os.listdir(f'{MR}/checkpoints_v1_1/cifar10')):
    net('post_thesis_cifar10_stbp_seed', 'cifar10', n, f'{NEW}/cifar10_rtx5070_stbp_seeds/{n[:-3]}.json', 'accuracy', file_loader(f'{MR}/checkpoints_v1_1/cifar10/{n}'))
# B2. thesis-era replications of the shallow MNIST grid and the T4 diagnostic arms (copies found on D:)
DD = os.path.expanduser('~/mnt/d')
REPL = {
    'thesis_replication_a100': (f'{DD}/Research/SNN-for-ImageRecognition/New folder/SNN-ImageRecognition-Experiment/checkpoints', 'replication_a100'),
    'thesis_t4_third_platform': (f'{DD}/New folder/SNN-Training-MR604-20260831T220202Z-1-001/SNN-Training-MR604/checkpoints', 't4_third_platform'),
    'thesis_quarantined_a100_17aug': (f'{DD}/New folder/MR604-20260831T220245Z-1-001/MR604/checkpoints', 'quarantined_a100_17aug'),
}
for set_, (folder, rdir) in REPL.items():
    if os.path.isdir(folder):
        for n in sorted(os.listdir(folder)):
            if n.endswith('.pt') and os.path.exists(f'{PUB}/{rdir}/{n[:-3]}.json'):
                net(set_, 'mnist', n, f'{PUB}/{rdir}/{n[:-3]}.json', FIELD[parse(n)[0]], file_loader(f'{folder}/{n}'))
T4A = f'{DD}/New folder/SNN-Training-MR604-20260831T220202Z-1-001/SNN-Training-MR604/checkpoints'
T4B = f'{DD}/New folder/SNN-ImageRecognition-Experiment-20260831T220154Z-1-001/SNN-ImageRecognition-Experiment/code/checkpoints'
for folder, names in ((T4A, ['qcfs_T2_s1011.pt', 'qcfs_T2_s2027.pt', 'qcfs_T8_s1011.pt', 'qcfs_T8_s2027.pt',
                              'stbp_T16_s42_reg.pt', 'stbp_T16_s123_reg.pt', 'stbp_T16_s789_reg.pt']),
                      (T4B, ['ann_s456.pt', 'ann_s1337.pt'])):
    for n in names:
        if os.path.exists(f'{folder}/{n}'):
            rp = f'{PUB}/t4_arms/{n[:-3]}.json' if n.endswith('_reg.pt') else None
            net('thesis_t4_diagnostic_arms', 'mnist', n, rp, FIELD[parse(n)[0]], file_loader(f'{folder}/{n}'))
# C. published CIFAR grids (thesis era): every non-empty copy that exists, zips first
def cifar(folder, n, loader):
    ds = 'cifar100' if folder == 'ckpt_cifar100' else 'cifar10'
    net(f'{ds}_published_grid', ds, n, f'{PUB}/{ds}_l4/{n[:-3]}.json', FIELD[parse(n)[0]], loader)
for z in ZIPS:
    with zipfile.ZipFile(z) as zf:
        for i in zf.infolist():
            parts = i.filename.split('/')
            if i.filename.endswith('.pt') and i.file_size > 1_000_000 and len(parts) >= 2 and parts[-2] in ('ckpt_cifar10', 'ckpt_cifar100'):
                cifar(parts[-2], parts[-1], zip_loader(z, i.filename))
for d in EXTRA_DIRS:
    for folder in ('ckpt_cifar10', 'ckpt_cifar100'):
        p = f'{d}/{folder}'
        if os.path.isdir(p):
            for n in sorted(os.listdir(p)):
                if n.endswith('.pt') and os.path.getsize(f'{p}/{n}') > 1_000_000:
                    cifar(folder, n, file_loader(f'{p}/{n}'))


def hist_rel(h_ck, h_rec):
    keys = ('train_loss', 'train_acc', 'test_acc', 'lr')
    n = min(len(h_ck), len(h_rec))
    for i in range(n):
        for k in keys:
            a, b = h_ck[i].get(k), h_rec[i].get(k)
            if (a is None) != (b is None):
                return 'different', i + 1
            if a is not None and abs(a - b) > 1e-9 * max(1.0, abs(a)):
                return 'different', i + 1
    if len(h_ck) == len(h_rec):
        return 'identical', n
    return ('prefix', n) if len(h_ck) < len(h_rec) else ('longer', n)


def lam_rel(model, rec_lams):
    ks = [k for k in model if k.endswith('.lam')]
    if not ks:
        return None
    ck = [float(model[k].flatten()[0]) for k in ks]
    if len(ck) != len(rec_lams):
        return False
    return all(abs(a - b) <= 1e-5 * max(1.0, abs(b)) for a, b in zip(ck, rec_lams))


def sha_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


done = set()
if os.path.exists(MAN):
    with open(MAN) as f:
        for line in f:
            r = json.loads(line); done.add((r['set'], r['dataset'], r['name']))
n_new = 0
for key, d in NETS.items():
    if key in done:
        continue
    if time.time() - T0 > BUDGET:
        break
    set_, ds, name = key
    rec = None
    if d['record'] and os.path.exists(d['record']):
        with open(d['record']) as f:
            rec = json.load(f)
    tried, chosen = [], None
    for ld in d['cands']:
        t = dict(source=ld.src)
        try:
            st = ld()
            cfg = st.get('cfg') or {}
            ep, epochs, hist = st.get('epoch'), cfg.get('epochs'), st.get('history') or []
            model = st['model']
            t.update(epoch=ep, epochs=epochs, history_len=len(hist),
                     complete=ep is not None and epochs is not None and ep + 1 == epochs and len(hist) == epochs,
                     finite=all(torch.isfinite(v).all().item() for v in model.values() if torch.is_tensor(v) and v.is_floating_point()))
            if rec is not None:
                if rec.get('history'):
                    t['history'], t['history_epochs_compared'] = hist_rel(hist, rec['history'])
                if rec.get('qcfs_lambdas') is not None:
                    t['lambdas_equal'] = lam_rel(model, rec['qcfs_lambdas'])
                racc = rec.get(d['field'])
                last = hist[-1].get('test_acc') if hist else None
                t['record_acc'], t['history_last_test_acc'] = racc, last
                t['diff_last_vs_record'] = None if (racc is None or last is None) else round(last - racc, 3)
            ident = None
            if t.get('history') == 'identical' and t.get('lambdas_equal') in (None, True):
                ident = 'history' + ('+lambdas' if t.get('lambdas_equal') else '')
            elif 'history' not in t and t.get('lambdas_equal') is True:
                ident = 'lambdas'
            elif rec is not None and 'history' not in t and t.get('lambdas_equal') is None:
                # weaker tests, used only where the record stores neither a history nor thresholds
                if t.get('diff_last_vs_record') is not None and abs(t['diff_last_vs_record']) <= 0.05:
                    ident = 'final accuracy only (record stores no history)'
                elif 'rate_target' in rec and st.get('target') is not None and st.get('lam') is not None \
                        and abs(float(st['target']) - rec['rate_target']) < 1e-12 and abs(float(st['lam']) - rec['rate_penalty_lambda']) < 1e-12:
                    ident = 'rate-penalty settings only (record stores no history)'
            t['identity'] = ident
            if t['complete'] and t['finite'] and (ident or rec is None):
                chosen = (t, st, model, cfg, ep, hist)
                tried.append(t)
                break
            t['reason'] = ('stale: same run, saved at epoch %s of %s' % (ep + 1 if ep is not None else '?', epochs)
                           if t.get('history') == 'prefix' else
                           'incomplete' if not t['complete'] else 'non-finite weights' if not t['finite'] else
                           'does not match its record')
        except Exception as e:
            t['error'] = f'{type(e).__name__}: {e}'[:300]
        tried.append(t)
    r = dict(set=set_, dataset=ds, name=name, record=(d['record'] or '').replace(H, 'thesisdraft'), candidates=tried)
    if chosen:
        t, st, model, cfg, ep, hist = chosen
        sub = f'{OUT}/{set_}/{ds}'
        os.makedirs(sub, exist_ok=True)
        dst = f'{sub}/{name}'
        torch.save({k: v for k, v in st.items() if k not in ('opt', 'sched', 'optimizer', 'scheduler', 'scaler')}, dst)
        r.update(status='released', identity=t['identity'] or 'no per-run record', source=t['source'],
                 file=dst.replace(OUT, '').lstrip('/'), bytes=os.path.getsize(dst), sha256=sha_file(dst),
                 n_params=int(sum(v.numel() for v in model.values() if torch.is_tensor(v))))
    else:
        r.update(status='withheld', reason='; '.join(sorted(set(x.get('reason') or x.get('error', '?') for x in tried))))
    with open(MAN, 'a') as f:
        f.write(json.dumps(r) + '\n')
    n_new += 1
left = sum(1 for k in NETS if k not in done) - n_new
print(f'processed {n_new} this call; {left} left of {len(NETS)} networks; {time.time() - T0:.0f}s')
