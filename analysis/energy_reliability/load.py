"""Load every per-run record of repository tag v1.1 into one flat table (no analysis here)."""
import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_REPO = _os.path.abspath(_os.path.join(_HERE, '..', '..'))
_OUT = _os.path.join(_HERE, 'output')
import glob
import json
import os
import re

E_MAC = 4.6            # pJ, 32-bit MAC (Horowitz 2014)
E_MAC8 = E_MAC / 16    # pJ, 8-bit MAC by the quadratic bit-width rule
E_TH, E_SI = 0.9, 1.89 # pJ per SOP: theoretical accumulate, measured 40 nm core

# dense MACs of the conventional network, by backbone (checked against the records' n_mac_ann)
N_MAC = {'mnist': 4241152, 'fmnist': 4241152, 'kmnist': 4241152, 'nmnist': 6518272,
         'cifar10': 153031680, 'cifar100': 153031680 + 512 * 90}

# input map side of each layer, for the zero-padding fan-out analysis
MAP = {'cnn28': {'conv1': 28, 'conv2': 14}, 'cnn34': {'conv1': 34, 'conv2': 17},
       'vgg32': {'conv1': 32, 'conv2': 16, 'conv3': 8, 'conv4': 8, 'conv5': 4, 'conv6': 4,
                 'conv7': 2, 'conv8': 2}}
BACKBONE = {'mnist': 'cnn28', 'fmnist': 'cnn28', 'kmnist': 'cnn28', 'nmnist': 'cnn34',
            'cifar10': 'vgg32', 'cifar100': 'vgg32'}


def platform_of(d):
    d = d.lower()
    if 'avgpool' in d:          # _env files: Colab Tesla T4
        return 'T4'
    if 'stbp_direct' in d:      # _env file: RTX 5070 Laptop GPU (LT68)
        return 'RTX 5070'
    for key, name in (('rtx5070', 'RTX 5070'), ('a100', 'A100'), ('t4_', 'T4'), ('/t4', 'T4'),
                      ('l4', 'L4'), ('cpu', 'CPU')):
        if key in d:
            return name
    return '?'


def dataset_of(d, fname, j):
    if j.get('dataset'):
        return {'nmist': 'nmnist'}.get(j['dataset'], j['dataset'])
    if 'cifar100' in d:
        return 'cifar100'
    if 'cifar10' in d:
        return 'cifar10'
    m = re.search(r'multidataset_rtx5070/(\w+)', d)
    if m:
        return {'nmist': 'nmnist'}.get(m.group(1), m.group(1))
    m = re.match(r'(fmnist|kmnist|mnist)_', fname)
    if m:
        return m.group(1)
    for part in d.split('/'):              # e.g. results_v1_1/stbp_direct/fmnist
        if part in ('fmnist', 'kmnist', 'mnist'):
            return part
    return 'mnist'


def load(root):
    rows = []
    for base in ('results', 'results_v1_1'):
        for f in sorted(glob.glob(os.path.join(root, base, '**', '*.json'), recursive=True)):
            fname = os.path.basename(f)
            d = os.path.relpath(os.path.dirname(f), root).replace('\\', '/')
            if fname.startswith('_') or 'quarantined' in d:
                continue
            try:
                j = json.load(open(f))
            except Exception:
                continue
            if not isinstance(j, dict) or 'accuracy' not in j:
                continue
            tag = j.get('tag', fname[:-5])
            pw = j.get('pathway')
            if pw is None:  # v1.1 L x T style records: method in the tag
                pw = 'qcfs_direct' if j.get('encoding') == 'direct' else 'qcfs'
                if tag.startswith('stbp'):
                    pw = 'stbp'
            method = {'qcfs_direct': 'qcfs'}.get(pw, pw)
            enc = j.get('encoding') or ('direct' if pw == 'qcfs_direct' else 'rate')
            T = j.get('T')
            L = j.get('L', j.get('qcfs_levels'))
            if method == 'qcfs' and L is None:
                L = T                       # thesis-grid QCFS sources are trained with L = T
            pool = j.get('pooling')
            if pool is None:
                pool = 'gated' if 'gated' in d or 'gated' in tag else ('avg' if 'avgpool' in d else 'spike_max')
            pool = {'gated_after': 'gated', 'gate': 'gated', 'gated_maxpool_rueckauer2017': 'gated',
                    'average': 'avg'}.get(pool, pool)
            if j.get('pool_kinds'):           # dose test: which of the five VGG-11 stages are max pooling
                pool = f"{j.get('rule', pool)}:{j['pool_kinds']}"
            ds = dataset_of(d, fname, j)
            rows.append(dict(
                file=os.path.join(d, fname), grid=d, tag=tag, dataset=ds, platform=platform_of(d),
                method=method, enc=enc, T=T, L=L, pool=pool, seed=j.get('seed'),
                acc=j.get('accuracy'), n_sop=j.get('n_sop'), residue=j.get('n_mac_residue') or 0.0,
                n_mac=j.get('n_mac_ann') or N_MAC.get(ds), rates=j.get('spike_rate_per_layer'),
                sop=j.get('sop_breakdown'), lat_gpu=j.get('latency_gpu_ms'),
                energy_ok=(j.get('energy_comparable', True) is not False),
                e_th=j.get('e_th_uj'), e_si=j.get('e_si_uj'), e_ann=j.get('e_ann_uj')))
    return rows


def e_q(r):
    """8-bit baseline energy in pJ."""
    return r['n_mac'] * E_MAC8


def e_snn(r, e_ac):
    """Modelled SNN energy in pJ at e_ac pJ per SOP; residual first-layer MACs at 4.6 pJ."""
    return r['n_sop'] * e_ac + r['residue'] * E_MAC


def crossover(r, n_sop=None, eq=None):
    """E*_AC against the 8-bit baseline, pJ; None if the SNN is never cheaper."""
    n = r['n_sop'] if n_sop is None else n_sop
    num = (e_q(r) if eq is None else eq) - r['residue'] * E_MAC
    return num / n if num > 0 else None


def g1(r, e_ac):
    """Gate G1 exactly as snnbench/gates.py applies it."""
    s_star = (E_MAC / e_ac) / r['T']
    rates = r['rates'] or {}
    viol = [k for k, v in rates.items() if v >= s_star]
    passed = len(viol) == 0
    if r['residue'] > 0:   # direct coding: the closed form is necessary, not sufficient
        passed = passed and (e_snn(r, e_ac) < r['n_mac'] * E_MAC)
    margin = max(rates.values()) / s_star - 1 if rates else None
    return passed, margin, viol
