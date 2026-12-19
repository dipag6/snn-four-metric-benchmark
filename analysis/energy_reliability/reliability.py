"""Reliability of SNN energy verdicts: the analysis fixed in ANALYSIS_PLAN.md (19 Dec 2026).

Run from the repository root:  python analysis/energy_reliability/reliability.py > analysis/energy_reliability/output/reliability.out
Every number the paper uses is printed here and saved in reliability.json.
"""
import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_REPO = _os.path.abspath(_os.path.join(_HERE, '..', '..'))
_OUT = _os.path.join(_HERE, 'output')
import itertools
import json
import math
import statistics as st
import sys
from collections import defaultdict

import numpy as np
from scipy import stats

sys.path.insert(0, _HERE)
from load import (load, e_q, e_snn, crossover, g1, E_MAC, E_MAC8, E_TH, E_SI, MAP, BACKBONE)

ROOT = sys.argv[1] if len(sys.argv) > 1 else _REPO
R = [r for r in load(ROOT)]
ALL_SNN = [r for r in R if r['method'] in ('stbp', 'qcfs')]
# records the harness itself flags as not comparable for energy (average pooling makes later layers run MACs)
# are left out of every energy question; they stay in the accuracy-only question Q4 if they qualify
SNN = [r for r in ALL_SNN if r['energy_ok']]
OUT = {}
print(f"left out of energy questions (energy_comparable = False in the record): {len(ALL_SNN) - len(SNN)} records")


def key(r):
    return (r['dataset'], r['grid'], r['method'], r['enc'], r['T'], r['L'], r['pool'])


def name(k):
    ds, grid, m, enc, T, L, pool = k
    lab = f"{ds}/{grid.split('/', 1)[1]}: {m}"
    if m == 'qcfs':
        lab += f" L={L}"
    lab += f" T={T} {enc}"
    if pool != 'spike_max':
        lab += f" [{pool}]"
    return lab


def tcrit(n):
    return stats.t.ppf(0.975, n - 1)


def summ(xs):
    n = len(xs)
    m = st.mean(xs)
    sd = st.stdev(xs) if n > 1 else 0.0
    h = tcrit(n) * sd / math.sqrt(n) if n > 1 else float('nan')
    return dict(n=n, mean=m, sd=sd, cv=sd / m if m else float('nan'), half=h, rel_half=h / m if m else float('nan'),
                lo=min(xs), hi=max(xs))


groups = defaultdict(list)
for r in SNN:
    groups[key(r)].append(r)
CONFIGS = {k: v for k, v in groups.items() if len(v) >= 3}
print(f"records: {len(R)} (SNN {len(SNN)}); configurations: {len(groups)}, with >= 3 networks: {len(CONFIGS)}")

# headline sets: the Table III grids of ICETE 2685
HEAD = {'mnist': 'results/primary_rtx5070', 'fmnist': 'results/multidataset_rtx5070/fmnist',
        'kmnist': 'results/multidataset_rtx5070/kmnist', 'nmnist': 'results/multidataset_rtx5070/nmist',
        'cifar10': 'results/cifar10_l4', 'cifar100': 'results/cifar100_l4'}


def stbp(grid, T, ds=None):
    return [r for r in SNN if r['grid'] == grid and r['method'] == 'stbp' and r['enc'] == 'rate'
            and r['T'] == T and r['pool'] == 'spike_max' and (ds is None or r['dataset'] == ds)]


# five-seed CIFAR-10 STBP: three L4 seeds plus the later seeds (T4 Colab; RTX 5070 for T16 s1337)
def cifar10_stbp5(T):
    return [r for r in SNN if r['dataset'] == 'cifar10' and r['method'] == 'stbp' and r['enc'] == 'rate'
            and r['T'] == T and r['grid'] in ('results/cifar10_l4', 'results_v1_1/cifar10_t4_stbp_seeds',
                                              'results_v1_1/cifar10_rtx5070_stbp_seeds')]


# ======================================================================== Q1 seed
print("\n" + "=" * 100 + "\nQ1  SEED: per-network crossover E*_AC (pJ) against the 8-bit baseline\n" + "=" * 100)
q1 = {}
for k, rs in sorted(CONFIGS.items(), key=lambda kv: name(kv[0])):
    xs = [crossover(r) for r in rs]
    if any(x is None for x in xs):
        q1[k] = dict(n=len(rs), none=sum(x is None for x in xs))
        continue
    s = summ(xs)
    s['x2685'] = e_q(rs[0]) / st.mean(r['n_sop'] for r in rs) if rs[0]['residue'] == 0 else \
        (e_q(rs[0]) - rs[0]['residue'] * E_MAC) / st.mean(r['n_sop'] for r in rs)
    s['nsop_cv'] = st.stdev([r['n_sop'] for r in rs]) / st.mean([r['n_sop'] for r in rs])
    q1[k] = s
rel = [v['rel_half'] for v in q1.values() if 'mean' in v]
cvs = [v['cv'] for v in q1.values() if 'mean' in v]
print(f"configurations with a crossover for every network: {len(rel)}; with no crossover for at least one network: "
      f"{sum(1 for v in q1.values() if 'none' in v)}")
print(f"CV of E*_AC across networks: median {np.median(cvs):.2%}, max {max(cvs):.2%}; 95% CI half-width / mean: "
      f"median {np.median(rel):.2%}, max {max(rel):.2%}")
print("\nHeadline sets (STBP T=4, the ICETE Table III grids, plus the other MNIST grids and five-seed CIFAR-10):")
head_rows = []
sets = [(ds, g, stbp(g, 4)) for ds, g in HEAD.items()]
sets += [('mnist', 'results/multidataset_rtx5070/mnist', stbp('results/multidataset_rtx5070/mnist', 4)),
         ('mnist', 'results/replication_a100', stbp('results/replication_a100', 4)),
         ('mnist', 'results/t4_third_platform', stbp('results/t4_third_platform', 4)),
         ('cifar10', 'cifar10 five seeds (L4 + T4)', cifar10_stbp5(4))]
for ds, g, rs in sets:
    rs = sorted(rs, key=lambda r: r['seed'])
    xs = [crossover(r) for r in rs]
    s = summ(xs)
    head_rows.append(dict(dataset=ds, grid=g, seeds=[r['seed'] for r in rs], per_network=xs, **s))
    print(f"  {ds:8s} {g:40s} n={s['n']} X={s['mean']:.3f}  SD={s['sd']:.3f}  CV={s['cv']:.2%}  95%CI +-{s['half']:.3f} "
          f"({s['rel_half']:.1%})  range {s['lo']:.3f}-{s['hi']:.3f}  per seed: " + ', '.join(f'{x:.3f}' for x in xs))
OUT['q1_headline'] = head_rows
OUT['q1_summary'] = dict(n_configs=len(rel), cv_median=float(np.median(cvs)), cv_max=float(max(cvs)),
                         relhalf_median=float(np.median(rel)), relhalf_max=float(max(rel)))
p1_sets = head_rows[:6]
P1 = all(h['rel_half'] < 0.05 for h in p1_sets)
print(f"\nP1 (95% CI half-width < 5% of mean, STBP T=4, every Table III dataset): {'HOLDS' if P1 else 'FAILS'}; "
      + ', '.join(f"{h['dataset']} {h['rel_half']:.1%}" for h in p1_sets))
OUT['P1'] = dict(holds=P1, values={h['dataset']: h['rel_half'] for h in p1_sets})

# exploratory: the membrane-state boundary per seed (MNIST STBP T=4), S and A as in ICETE 2685
S_SITES, A_ACC = 37760, 47178
print("\n[exploratory E2] membrane-state boundary per seed, MNIST STBP T=4, primary grid:")
e2 = {}
for e_ac in (0.9, 1.0, 1.1):
    vals = [(e_q(r) - r['n_sop'] * e_ac) / (2 * 4 * S_SITES - A_ACC)
            for r in sorted(stbp(HEAD['mnist'], 4), key=lambda r: r['seed'])]
    mean_ns = st.mean(r['n_sop'] for r in stbp(HEAD['mnist'], 4))
    at_mean = (e_q(stbp(HEAD['mnist'], 4)[0]) - mean_ns * e_ac) / (2 * 4 * S_SITES - A_ACC)
    e2[e_ac] = dict(per_seed=vals, at_mean=at_mean, cv=st.stdev(vals) / st.mean(vals))
    print(f"  E_AC={e_ac}: at mean N_SOP {at_mean:.3f} pJ; per seed " + ', '.join(f'{v:.3f}' for v in vals)
          + f"; CV {e2[e_ac]['cv']:.1%} (E*_AC CV {head_rows[0]['cv']:.1%})")
OUT['E2'] = e2

# ======================================================================== Q2 platform
print("\n" + "=" * 100 + "\nQ2  PLATFORM: MNIST grid on RTX 5070, A100 and T4 (seeds 42, 123, 789)\n" + "=" * 100)
PLAT = {'RTX 5070': 'results/primary_rtx5070', 'A100': 'results/replication_a100', 'T4': 'results/t4_third_platform'}
q2 = []
for (m, enc, T) in [('stbp', 'rate', 4), ('stbp', 'rate', 8), ('stbp', 'rate', 16), ('qcfs', 'rate', 2), ('qcfs', 'rate', 4),
                    ('qcfs', 'rate', 8), ('qcfs', 'direct', 2), ('qcfs', 'direct', 4), ('qcfs', 'direct', 8)]:
    row = dict(config=f'{m} {enc} T={T}')
    per = {}
    for p, g in PLAT.items():
        rs = sorted([r for r in SNN if r['grid'] == g and r['method'] == m and r['enc'] == enc and r['T'] == T
                     and r['pool'] == 'spike_max'], key=lambda r: r['seed'])
        per[p] = rs
    ref = per['RTX 5070']
    ns_ref = st.mean(r['n_sop'] for r in ref)
    row['seed_cv_rtx'] = st.stdev([r['n_sop'] for r in ref]) / ns_ref
    for p, rs in per.items():
        ns = st.mean(r['n_sop'] for r in rs)
        row[f'nsop_{p}'] = ns
        row[f'dnsop_{p}'] = ns / ns_ref - 1
        xs = [crossover(r) for r in rs]
        row[f'x_{p}'] = (st.mean(xs) if all(x is not None for x in xs) else None)
        row[f'g1_{p}'] = {e: [g1(r, e)[0] for r in rs] for e in (E_TH, E_SI)}
        row[f'cheaper_{p}'] = {e: [e_snn(r, e) < e_q(r) for r in rs] for e in (E_TH, E_SI)}
        row[f'acc_{p}'] = st.mean(r['acc'] for r in rs)
        row[f'seeds_{p}'] = [r['seed'] for r in rs]
    dmax = max(abs(row[f'dnsop_{p}']) for p in PLAT)
    flips_g1 = any(len(set(sum((row[f'g1_{p}'][e] for p in PLAT), []))) > 1 for e in (E_TH, E_SI))
    flips_e = any(len(set(sum((row[f'cheaper_{p}'][e] for p in PLAT), []))) > 1 for e in (E_TH, E_SI))
    row.update(dmax=dmax, flips_g1=flips_g1, flips_energy=flips_e)
    q2.append(row)
    xs = '  '.join(f"{p}: N_SOP {row[f'dnsop_{p}']:+.1%}" + (f", X {row[f'x_{p}']:.3f}" if row[f'x_{p}'] else ", X none")
                   for p in PLAT)
    print(f"  {row['config']:18s} seed CV(RTX) {row['seed_cv_rtx']:.1%} | {xs} | G1 verdict differs: {flips_g1}; "
          f"energy sign differs: {flips_e}")
x_rtx = q2[0]['x_RTX 5070']; x_t4 = q2[0]['x_T4']
P2 = abs(x_t4 / x_rtx - 1) < 0.03
print(f"\nP2 (T4 mean E*_AC of STBP T=4 within 3% of RTX): {'HOLDS' if P2 else 'FAILS'} "
      f"(RTX {x_rtx:.3f}, A100 {q2[0]['x_A100']:.3f}, T4 {x_t4:.3f}; T4 vs RTX {x_t4 / x_rtx - 1:+.2%})")
print("  NOTE: the T4 grid's 2685-style crossover (1.1203) was printed during loader validation, before this script ran.")
OUT['q2'] = [{k: v for k, v in row.items() if not k.startswith('g1_') and not k.startswith('cheaper_')} | {
    'flips_g1': row['flips_g1'], 'flips_energy': row['flips_energy']} for row in q2]
OUT['P2'] = dict(holds=P2, x_rtx=x_rtx, x_a100=q2[0]['x_A100'], x_t4=x_t4)
# per-seed, paired across platforms (same seed): relative N_SOP differences, all nine configurations
paired = []
for (m, enc, T) in [('stbp', 'rate', 4), ('stbp', 'rate', 8), ('stbp', 'rate', 16), ('qcfs', 'rate', 2), ('qcfs', 'rate', 4),
                    ('qcfs', 'rate', 8), ('qcfs', 'direct', 2), ('qcfs', 'direct', 4), ('qcfs', 'direct', 8)]:
    for seed in (42, 123, 789):
        vals = {}
        for p, g in PLAT.items():
            rr = [r for r in SNN if r['grid'] == g and r['method'] == m and r['enc'] == enc and r['T'] == T and r['seed'] == seed]
            if rr:
                vals[p] = rr[0]['n_sop']
        if len(vals) == 3:
            paired.append(max(vals.values()) / min(vals.values()) - 1)
print(f"  same network seed across three platforms: N_SOP max/min - 1: median {np.median(paired):.1%}, max {max(paired):.1%} "
      f"(n = {len(paired)} seed-configurations)")
OUT['q2_paired'] = dict(median=float(np.median(paired)), max=float(max(paired)), n=len(paired))

# ======================================================================== Q3 G1 stability
print("\n" + "=" * 100 + "\nQ3  G1 VERDICT STABILITY across networks of one configuration\n" + "=" * 100)
q3 = {E_TH: dict(pass_=0, fail=0, split=[]), E_SI: dict(pass_=0, fail=0, split=[])}
q3_rate = {E_TH: 0, E_SI: 0}
margins_unanimous, margins_split = [], []
for k, rs in CONFIGS.items():
    for e in (E_TH, E_SI):
        vs = [g1(r, e) for r in rs]
        ok = [v[0] for v in vs]
        mm = st.mean(v[1] for v in vs)
        rate_ok = [len(v[2]) == 0 for v in vs]
        if len(set(rate_ok)) > 1:
            q3_rate[e] += 1
        if all(ok):
            q3[e]['pass_'] += 1; margins_unanimous.append(abs(mm))
        elif not any(ok):
            q3[e]['fail'] += 1; margins_unanimous.append(abs(mm))
        else:
            q3[e]['split'].append(dict(config=name(k), n=len(rs), n_pass=sum(ok), mean_margin=mm,
                                       margins=[v[1] for v in vs]))
            margins_split.append(abs(mm))
for e in (E_TH, E_SI):
    print(f"  E_AC = {e} pJ: {len(CONFIGS)} configurations; unanimous pass {q3[e]['pass_']}, unanimous fail {q3[e]['fail']}, "
          f"split {len(q3[e]['split'])} (split on the rate condition alone: {q3_rate[e]})")
    for s in sorted(q3[e]['split'], key=lambda s: abs(s['mean_margin'])):
        print(f"      split: {s['config']:60s} {s['n_pass']}/{s['n']} pass; mean margin {s['mean_margin']:+.1%}; "
              f"per network " + ', '.join(f'{m:+.1%}' for m in s['margins']))
big_split = [s for e in (E_TH, E_SI) for s in q3[e]['split'] if abs(s['mean_margin']) >= 0.10]
P3 = len(big_split) == 0
print(f"\nP3 (splits only where |mean margin| < 10%): {'HOLDS' if P3 else 'FAILS'}; splits with |margin| >= 10%: {len(big_split)}")
for s in big_split:
    print(f"      {s['config']}  mean margin {s['mean_margin']:+.1%}")
OUT['q3'] = {str(e): dict(n=len(CONFIGS), unanimous_pass=q3[e]['pass_'], unanimous_fail=q3[e]['fail'],
                          split=len(q3[e]['split']), split_rate_only=q3_rate[e],
                          splits=[dict(config=s['config'], n=s['n'], n_pass=s['n_pass'], mean_margin=s['mean_margin'])
                                  for s in q3[e]['split']]) for e in (E_TH, E_SI)}
OUT['P3'] = dict(holds=P3, n_big_splits=len(big_split), big_splits=[s['config'] for s in big_split])

# ======================================================================== Q4 G2 reliability
print("\n" + "=" * 100 + "\nQ4  G2 SCREEN RELIABILITY\n" + "=" * 100)


def p_pass3(sig):
    return 1 - math.exp(-1 / sig ** 2)


print("(a) analytic, normal accuracies, three seeds: P(pass) = 1 - exp(-1/sigma^2)")
for sig in (0.3, 0.5, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.5, 2.0):
    print(f"     sigma {sig:.1f} pp: P(pass, 3 seeds) {p_pass3(sig):.3f}")
rng = np.random.default_rng(20261219)


def p_pass_esc(sig, n_mc=200000):
    x = rng.normal(0, sig, size=(n_mc, 5))
    s3 = x[:, :3].std(axis=1, ddof=1)
    s5 = x.std(axis=1, ddof=1)
    return float(np.mean((s3 < 1) | ((s3 >= 1) & (s5 < 1))))


curve = {}
for sig in (0.3, 0.5, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.5, 2.0):
    curve[sig] = dict(p3=p_pass3(sig), p_esc=p_pass_esc(sig))
    print(f"     sigma {sig:.1f} pp: P(pass, 3 seeds then 5 on escalation) {curve[sig]['p_esc']:.3f}")
# where P(pass with escalation) = 0.5
lo, hi = 0.5, 3.0
for _ in range(30):
    mid = (lo + hi) / 2
    if p_pass_esc(mid, 100000) > 0.5:
        lo = mid
    else:
        hi = mid
sig_half_esc = (lo + hi) / 2
print(f"     coin flip: sigma {1 / math.sqrt(math.log(2)):.3f} pp (three seeds), {sig_half_esc:.2f} pp (with escalation)")
OUT['q4_analytic'] = dict(curve={str(k): v for k, v in curve.items()}, sigma_half_3=1 / math.sqrt(math.log(2)),
                          sigma_half_esc=sig_half_esc)

print("\n(b) empirical: Fashion-MNIST L x T cells, five CPU-evaluated + ten RTX-evaluated networks")
cells = defaultdict(list)
for r in SNN:
    if r['dataset'] == 'fmnist' and r['grid'] in ('results_v1_1/lxt_cpu/fmnist', 'results_v1_1/fmnist_rtx5070_lxt/fmnist') \
            and r['pool'] == 'spike_max':
        cells[(r['L'], r['T'], r['enc'])].append(r)
q4 = []
for ck in sorted(cells):
    rs = cells[ck]
    acc = [r['acc'] for r in rs]
    n = len(acc)
    sd_all = st.stdev(acc)
    truth = sd_all < 1
    p_pass_tot = 0.0
    triples = list(itertools.combinations(range(n), 3))
    for t in triples:
        s3 = st.stdev([acc[i] for i in t])
        if s3 < 1:
            p_pass_tot += 1
        else:
            rest = [i for i in range(n) if i not in t]
            sups = list(itertools.combinations(rest, 2))
            p_pass_tot += sum(st.stdev([acc[i] for i in t + s]) < 1 for s in sups) / len(sups)
    p_pass = p_pass_tot / len(triples)
    p_dis = (1 - p_pass) if truth else p_pass
    q4.append(dict(L=ck[0], T=ck[1], enc=ck[2], n=n, mean=st.mean(acc), sd=sd_all, truth_pass=truth, p_pass=p_pass,
                   p_disagree=p_dis, analytic_p_pass=p_pass_esc(sd_all, 100000)))
    print(f"   L={ck[0]} T={ck[1]} {ck[2]:6s} n={n:2d} acc {st.mean(acc):6.2f} SD15 {sd_all:5.2f} pp -> "
          f"{'pass' if truth else 'fail'}; screen passes {p_pass:6.1%}; disagrees {p_dis:6.1%} "
          f"(normal model with SD15: passes {q4[-1]['analytic_p_pass']:.1%})")
print(f"   mean disagreement over the {len(q4)} cells: {st.mean(c['p_disagree'] for c in q4):.1%}")
for c in q4:
    if c['L'] == 4 and c['T'] == 8 and c['enc'] == 'rate':
        accs = sorted(r['acc'] for r in cells[(4, 8, 'rate')])
        print(f"   accuracies of the cell L=4 T=8 rate (sorted): " + ', '.join(f'{a:.2f}' for a in accs))
OUT['q4_mean_disagree'] = st.mean(c['p_disagree'] for c in q4)
near = [c for c in q4 if abs(c['sd'] - 1) <= 0.3]
low = [c for c in q4 if c['sd'] < 0.5]
P4a = any(c['p_disagree'] > 0.20 for c in near)
P4b = all(c['p_disagree'] < 0.05 for c in low)
print(f"\nP4: near-limit cells (|SD15 - 1| <= 0.3): {len(near)}; any disagreeing > 20%: {P4a}. "
      f"Cells with SD15 < 0.5: {len(low)}; all disagreeing < 5%: {P4b}. -> {'HOLDS' if (P4a and P4b) else 'FAILS'}")
OUT['q4'] = q4
OUT['P4'] = dict(holds=P4a and P4b, part_a=P4a, part_b=P4b, n_near=len(near), n_low=len(low))

# ======================================================================== Q5 operation count
print("\n" + "=" * 100 + "\nQ5  OPERATION COUNT: zero-padding fan-out, uniform spike positions (exact for 2 x 2 maps)\n" + "=" * 100)


def ratio(h):
    """mean true fan-out / nominal fan-out of a 3x3, stride-1, padding-1 conv on an h x h map, spikes uniform"""
    if h == 1:
        return 1 / 9
    return ((h - 2) * 3 + 2 * 2) ** 2 / (9 * h * h)


for bb, maps in MAP.items():
    print(f"  {bb}: " + ', '.join(f"{l} ({h}x{h}) {ratio(h):.3f}" for l, h in maps.items()))


def nsop_true(r, exact_only=False):
    """SOPs with the true zero-padding fan-out: uniform spike positions, or only the 2 x 2 layers (exact)."""
    maps = MAP[BACKBONE[r['dataset']]]
    tot, exact = 0.0, 0.0
    for l, v in r['sop'].items():
        if v['kind'] != 'AC':
            continue
        f = ratio(maps[l]) if l in maps else 1.0
        if exact_only and not (l in maps and maps[l] == 2):
            f = 1.0
        tot += v['ops'] * f
        if l in maps and maps[l] == 2:
            exact += v['ops']
    return tot, exact


# dense and valid-only MACs of the conventional network (exploratory symmetric convention)
LAYER_MACS = {'cnn28': {'conv1': 225792, 'conv2': 3612672, 'fc': 401408 + 1280},
              'cnn34': {'conv1': 665856, 'conv2': 5326848, 'fc': 524288 + 1280},
              'vgg32': {'conv1': 1769472, 'conv2': 18874368, 'conv3': 18874368, 'conv4': 37748736, 'conv5': 18874368,
                        'conv6': 37748736, 'conv7': 9437184, 'conv8': 9437184, 'fc': 262144 + 5120}}


def mac_valid(bb, ds):
    tot = 0
    for l, m in LAYER_MACS[bb].items():
        if l == 'fc':
            tot += m + (46080 if ds == 'cifar100' else 0)
        else:
            tot += m * ratio(MAP[bb][l])
    return tot


q5 = []
for ds, g in HEAD.items():
    for T in (4, 8, 16):
        rs = stbp(g, T)
        if not rs:
            continue
        over = []
        xs_asym, xs_sym, xs_exact, share_exact = [], [], [], []
        for r in rs:
            nt, ex = nsop_true(r)
            ne, _ = nsop_true(r, exact_only=True)
            over.append(r['n_sop'] / nt - 1)
            share_exact.append(ex / r['n_sop'])
            xs_asym.append(e_q(r) / nt)
            xs_exact.append(e_q(r) / ne)
            xs_sym.append(mac_valid(BACKBONE[ds], ds) * E_MAC8 / nt)
        x0 = st.mean(crossover(r) for r in rs)
        row = dict(dataset=ds, T=T, n=len(rs), overstatement=st.mean(over), share_exact=st.mean(share_exact), x=x0,
                   x_asym=st.mean(xs_asym), x_exact=st.mean(xs_exact), x_sym=st.mean(xs_sym))
        q5.append(row)
        print(f"  {ds:8s} STBP T={T:2d} n={len(rs)}: N_SOP over-stated by {row['overstatement']:.1%} "
              f"(2x2-map share of SOPs: {row['share_exact']:.1%}); E*_AC {x0:.3f} -> {row['x_asym']:.3f} pJ "
              f"(SNN corrected, dense baseline; {row['x_asym'] / x0 - 1:+.1%}); 2x2 layers only (exact): "
              f"{row['x_exact']:.3f} ({row['x_exact'] / x0 - 1:+.1%}); [exploratory, both corrected] "
              f"{row['x_sym']:.3f} pJ ({row['x_sym'] / x0 - 1:+.1%})")
OUT['q5'] = q5
mn = [r for r in q5 if r['dataset'] == 'mnist' and r['T'] == 4][0]
P5 = bool((mn["x_asym"] / mn["x"] - 1) > head_rows[0]["rel_half"])
print(f"\nP5 (MNIST STBP T=4: operation-count bound > seed CI half-width): {'HOLDS' if P5 else 'FAILS'} "
      f"({mn['x_asym'] / mn['x'] - 1:.1%} vs {head_rows[0]['rel_half']:.1%})")
OUT['P5'] = dict(holds=P5, opcount=mn['x_asym'] / mn['x'] - 1, seed=head_rows[0]['rel_half'])
print("\n[exploratory] does the correction move a verdict at a published constant? (STBP, Table III grids)")
moved = []
for row in q5:
    for e in (E_TH, E_SI):
        before = row['x'] > e
        after = row['x_asym'] > e
        if before != after:
            moved.append(dict(dataset=row['dataset'], T=row['T'], e_ac=e, x=row['x'], x_asym=row['x_asym'],
                              x_exact=row['x_exact']))
            print(f"    {row['dataset']} STBP T={row['T']} at {e} pJ: SNN cheaper? {before} -> {after} "
                  f"(E*_AC {row['x']:.3f} -> {row['x_asym']:.3f}; 2x2 layers only {row['x_exact']:.3f})")
OUT['q5_moved'] = moved
# all configurations whose records carry a per-layer breakdown: how many change bracket class under the correction
cls_change = defaultdict(int)
n_with = 0
for k, rs in CONFIGS.items():
    if not all(r['sop'] for r in rs) or not all(r['energy_ok'] for r in rs):
        continue
    xs0 = [crossover(r) for r in rs]
    xs1 = [crossover(r, n_sop=nsop_true(r)[0]) for r in rs]
    if any(x is None for x in xs0 + xs1):
        continue
    n_with += 1
    c0 = 'below' if st.mean(xs0) < E_TH else ('inside' if st.mean(xs0) <= E_SI else 'above')
    c1 = 'below' if st.mean(xs1) < E_TH else ('inside' if st.mean(xs1) <= E_SI else 'above')
    if c0 != c1:
        cls_change[f'{c0}->{c1}'] += 1
print(f"    configurations with a per-layer breakdown and a crossover for every network: {n_with}; "
      f"bracket class changed by the correction: {dict(cls_change)}")
OUT['q5_class_change'] = dict(n=n_with, changes=dict(cls_change))

# ======================================================================== Q6 constant
print("\n" + "=" * 100 + "\nQ6  CONSTANT: where each configuration's mean crossover lies relative to 0.9-1.89 pJ\n" + "=" * 100)
cls = defaultdict(list)
straddle = []
for k, v in q1.items():
    if 'none' in v:
        cls['never cheaper (for at least one network)'].append(k)
        continue
    m = v['mean']
    c = 'below 0.9 (8-bit cheaper at both)' if m < E_TH else ('above 1.89 (SNN cheaper at both)' if m > E_SI
                                                               else 'inside the bracket (constant decides)')
    cls[c].append(k)
    for e in (E_TH, E_SI):
        if v['lo'] < e < v['hi']:
            straddle.append((name(k), e, v['lo'], v['hi']))
for c, ks in cls.items():
    by = defaultdict(int)
    for k in ks:
        by[k[0]] += 1
    print(f"  {c:45s} {len(ks):4d}   by dataset: {dict(by)}")
print(f"  configurations whose networks straddle a published constant (seed decides the verdict there): {len(straddle)}")
for s in straddle:
    print(f"      {s[0]:60s} at {s[1]} pJ: networks range {s[2]:.3f}-{s[3]:.3f}")
OUT['q6'] = {c: len(ks) for c, ks in cls.items()}
# [exploratory E4] the residual first-layer MACs of direct coding charged at the 8-bit cost instead of 4.6 pJ
e4 = defaultdict(int)
for k, v in q1.items():
    if 'none' not in v:
        continue
    rs = CONFIGS[k]
    xs = [((e_q(r) - r['residue'] * E_MAC8) / r['n_sop']) if e_q(r) > r['residue'] * E_MAC8 else None for r in rs]
    if any(x is None for x in xs):
        e4['still never cheaper'] += 1
    else:
        m = st.mean(xs)
        e4['below 0.9' if m < E_TH else ('inside' if m <= E_SI else 'above 1.89')] += 1
print(f"  [exploratory E4] 'never cheaper' configurations if residual MACs cost 0.2875 pJ (8-bit): {dict(e4)}")
OUT['E4'] = dict(e4)
OUT['q6_straddle'] = [dict(config=s[0], e_ac=s[1], lo=s[2], hi=s[3]) for s in straddle]

# ======================================================================== Q7 budget
print("\n" + "=" * 100 + "\nQ7  BUDGET for STBP T=4 against 8-bit (relative range of E*_AC each source spans)\n" + "=" * 100)
q7 = []
for h in head_rows[:6]:
    ds = h['dataset']
    seed = (h['mean'] + h['half']) / (h['mean'] - h['half']) - 1
    op = [r for r in q5 if r['dataset'] == ds and r['T'] == 4][0]
    opc = op['x_asym'] / op['x'] - 1
    plat = None
    if ds == 'mnist':
        xs = [q2[0][f'x_{p}'] for p in PLAT]
        plat = max(xs) / min(xs) - 1
    const = E_SI / E_TH - 1
    items = [('constant bracket', const), ('operation count', opc), ('seed (95% CI)', seed)]
    if plat is not None:
        items.append(('platform', plat))
    order = [n for n, _ in sorted(items, key=lambda t: -t[1])]
    q7.append(dict(dataset=ds, seed=seed, opcount=opc, platform=plat, constant=const, order=order))
    print(f"  {ds:8s} " + '; '.join(f'{n} {v:.1%}' for n, v in items) + f"   ranking: {' > '.join(order)}")
P6 = all(q['order'][0] == 'constant bracket' and q['order'][1] == 'operation count' for q in q7)
print(f"\nP6 (constant > operation count > seed and platform, every dataset): {'HOLDS' if P6 else 'FAILS'}")
OUT['q7'] = q7
OUT['P6'] = dict(holds=P6)

print("\n" + "=" * 100 + "\nPREDICTIONS: " + ', '.join(f"{p} {'held' if OUT[p]['holds'] else 'failed'}" for p in
                                                       ('P1', 'P2', 'P3', 'P4', 'P5', 'P6')))
json.dump(OUT, open(_os.path.join(_OUT, 'reliability.json'), 'w'), indent=1, default=str)

# ======================================================================== [exploratory E5] decisive margin
print("\n[exploratory E5] G1 with the margin of whichever condition decides it (rate, or energy for direct coding)")


def decisive(r, e):
    p, m_rate, _ = g1(r, e)
    m = m_rate
    if r['residue'] > 0:
        m = max(m_rate, (r['n_sop'] * e + r['residue'] * E_MAC) / (r['n_mac'] * E_MAC) - 1)
    return m


e5 = {}
for e in (E_TH, E_SI):
    near, near_split, split_far, n_all = 0, 0, 0, 0
    for k, rs in CONFIGS.items():
        ms = [decisive(r, e) for r in rs]
        ok = [g1(r, e)[0] for r in rs]
        n_all += 1
        is_split = len(set(ok)) > 1
        if abs(st.mean(ms)) < 0.05:
            near += 1
            near_split += is_split
        elif is_split:
            split_far += 1
    e5[e] = dict(n=n_all, within5=near, within5_split=near_split, split_beyond5=split_far)
    print(f"  E_AC = {e}: configurations within 5% of the deciding threshold {near}, of which split {near_split}; "
          f"splits beyond 5%: {split_far}")
OUT['E5'] = {str(k): v for k, v in e5.items()}
json.dump(OUT, open(_os.path.join(_OUT, 'reliability.json'), 'w'), indent=1, default=str)
