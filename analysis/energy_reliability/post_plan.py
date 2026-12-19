"""Post-plan analyses for the energy-reliability paper (added 19 Dec 2026, after reliability.py had been run).

None of these was in ANALYSIS_PLAN.md. They were added after reading the submitted thesis, which
already reports the point estimates of PP1 and the fault that PP2 guards against. Everything printed here is labelled
post-plan in the paper.

PP1  baseline-cost convention: the 8-bit baseline at Horowitz's measured 0.23 pJ per integer MAC (0.2 pJ multiply +
     0.03 pJ add) instead of the quadratic rule (4.6/16 = 0.2875 pJ). Network by network, all 242 configurations.
PP2  exact operation bound (thesis 3.16): a spiking layer cannot perform more than T times its dense MACs, so every
     record is checked per layer where it carries a breakdown and in total where it does not.

Run from the repository root:  python analysis/energy_reliability/post_plan.py > analysis/energy_reliability/output/post_plan.out
"""
import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_REPO = _os.path.abspath(_os.path.join(_HERE, '..', '..'))
_OUT = _os.path.join(_HERE, 'output')
import json
import math
import statistics as st
import sys
from collections import defaultdict

from scipy import stats

sys.path.insert(0, _HERE)
from load import load, e_q, crossover, E_MAC, E_MAC8, E_TH, E_SI, BACKBONE

ROOT = sys.argv[1] if len(sys.argv) > 1 else _REPO
R = load(ROOT)
SNN = [r for r in R if r['method'] in ('stbp', 'qcfs') and r['energy_ok']]
E_INT8 = 0.23           # pJ, Horowitz (2014) 45 nm: 8-bit integer multiply 0.2 pJ + add 0.03 pJ
OUT = {}


def key(r):
    return (r['dataset'], r['grid'], r['method'], r['enc'], r['T'], r['L'], r['pool'])


groups = defaultdict(list)
for r in SNN:
    groups[key(r)].append(r)
CONFIGS = {k: v for k, v in groups.items() if len(v) >= 3}
print(f"energy records {len(SNN)}; configurations with >= 3 networks {len(CONFIGS)}")


def x_int8(r):
    num = r['n_mac'] * E_INT8 - r['residue'] * E_MAC
    return num / r['n_sop'] if num > 0 else None


def cls_of(xs):
    if any(x is None for x in xs):
        return 'never'
    m = st.mean(xs)
    return 'below' if m < E_TH else ('inside' if m <= E_SI else 'above')


# ------------------------------------------------------------------------------------------------ PP1
print("\nPP1  8-bit baseline at the measured 0.23 pJ per MAC instead of the quadratic 0.2875 pJ")
c0, c1, trans = defaultdict(int), defaultdict(int), defaultdict(int)
straddle = []
for k, rs in CONFIGS.items():
    a = cls_of([crossover(r) for r in rs])
    xs = [x_int8(r) for r in rs]
    b = cls_of(xs)
    c0[a] += 1
    c1[b] += 1
    if a != b:
        trans[f'{a}->{b}'] += 1
    if b != 'never':
        for e in (E_TH, E_SI):
            if min(xs) < e < max(xs):
                straddle.append(dict(config=f"{k[0]}/{k[1].split('/', 1)[1]}: {k[2]} L={k[5]} T={k[4]} {k[3]} [{k[6]}]",
                                     e_ac=e, lo=min(xs), hi=max(xs), n=len(xs)))
print(f"  quadratic rule: {dict(c0)}")
print(f"  measured 0.23 : {dict(c1)}")
print(f"  class changes : {dict(trans)}")
print(f"  configurations whose networks straddle a published constant at 0.23 pJ: {len(straddle)}")
for s in straddle:
    print(f"      {s['config']:70s} at {s['e_ac']} pJ: networks {s['lo']:.3f}-{s['hi']:.3f} (n={s['n']})")
OUT['pp1_classes_quadratic'] = dict(c0)
OUT['pp1_classes_int8'] = dict(c1)
OUT['pp1_transitions'] = dict(trans)
OUT['pp1_straddle'] = straddle

HEAD = [('mnist', 'results/primary_rtx5070'), ('mnist', 'results/multidataset_rtx5070/mnist'),
        ('mnist', 'results/replication_a100'), ('mnist', 'results/t4_third_platform'),
        ('fmnist', 'results/multidataset_rtx5070/fmnist'), ('kmnist', 'results/multidataset_rtx5070/kmnist'),
        ('nmnist', 'results/multidataset_rtx5070/nmist'), ('cifar10', 'results/cifar10_l4'),
        ('cifar100', 'results/cifar100_l4')]
rows = []
print("\n  STBP T=4 (rate-coded input, no residue), crossover per network at 0.2875 and at 0.23 pJ per MAC:")
for ds, g in HEAD:
    rs = sorted([r for r in SNN if r['grid'] == g and r['method'] == 'stbp' and r['enc'] == 'rate' and r['T'] == 4
                 and r['pool'] == 'spike_max' and r['dataset'] == ds], key=lambda r: r['seed'])
    q = [crossover(r) for r in rs]
    m = [x_int8(r) for r in rs]
    n = len(m)
    half = stats.t.ppf(0.975, n - 1) * st.stdev(m) / math.sqrt(n)
    below = sum(x < E_TH for x in m)
    rows.append(dict(dataset=ds, grid=g, seeds=[r['seed'] for r in rs], quad=q, int8=m, mean=st.mean(m), half=half,
                     n_below_09=below, ratio=st.mean(m) / st.mean(q)))
    print(f"    {ds:8s} {g:38s} seeds {[r['seed'] for r in rs]}: quadratic " + ', '.join(f'{x:.3f}' for x in q)
          + f" | 0.23 pJ: " + ', '.join(f'{x:.3f}' for x in m)
          + f"  mean {st.mean(m):.3f} +- {half:.3f}; networks below 0.9 pJ: {below}/{n}")
OUT['pp1_stbp_t4'] = rows
print(f"  relative range spanned by the two baseline conventions (residue-free): {E_MAC8 / E_INT8 - 1:.1%}")
OUT['pp1_range'] = E_MAC8 / E_INT8 - 1

# ------------------------------------------------------------------------------------------------ PP2
print("\nPP2  exact operation bound: ops of a spiking layer <= T x its dense MACs")
LAYER_MACS = {'cnn28': {'conv1': 225792, 'conv2': 3612672, 'fc1': 401408, 'fc2': 1280},
              'cnn34': {'conv1': 665856, 'conv2': 5326848, 'fc1': 524288, 'fc2': 1280},
              'vgg32': {'conv1': 1769472, 'conv2': 18874368, 'conv3': 18874368, 'conv4': 37748736,
                        'conv5': 18874368, 'conv6': 37748736, 'conv7': 9437184, 'conv8': 9437184, 'fc1': 262144,
                        'fc2': 5120}}
n_layer, n_breach_layer, worst_layer = 0, 0, (0.0, None)
n_tot, n_breach_tot, worst_tot = 0, 0, (0.0, None)
max_rate = (0.0, None)
for r in SNN:
    bb = BACKBONE[r['dataset']]
    if r['sop']:
        for l, v in r['sop'].items():
            if v['kind'] != 'AC':
                continue
            mac = LAYER_MACS[bb][l] * (10 if (r['dataset'] == 'cifar100' and l == 'fc2') else 1)
            q = v['ops'] / (r['T'] * mac)
            n_layer += 1
            n_breach_layer += q > 1
            if q > worst_layer[0]:
                worst_layer = (q, f"{r['file']} {l}")
    q = r['n_sop'] / (r['T'] * r['n_mac'])
    n_tot += 1
    n_breach_tot += q > 1
    if q > worst_tot[0]:
        worst_tot = (q, r['file'])
    for l, v in (r['rates'] or {}).items():
        if v > max_rate[0]:
            max_rate = (v, f"{r['file']} {l}")
print(f"  layer instances checked {n_layer}, breaches {n_breach_layer}; largest ops/(T x MACs) {worst_layer[0]:.3f} "
      f"({worst_layer[1]})")
print(f"  records checked in total {n_tot}, breaches {n_breach_tot}; largest N_SOP/(T x N_MAC) {worst_tot[0]:.3f} "
      f"({worst_tot[1]})")
print(f"  largest recorded per-layer spike rate {max_rate[0]:.3f} ({max_rate[1]})")
OUT['pp2'] = dict(layers=n_layer, layer_breaches=n_breach_layer, worst_layer=worst_layer[0], records=n_tot,
                  record_breaches=n_breach_tot, worst_record=worst_tot[0], max_rate=max_rate[0],
                  with_breakdown=sum(1 for r in SNN if r['sop']))
json.dump(OUT, open(_os.path.join(_OUT, 'post_plan.json'), 'w'), indent=1, default=str)
