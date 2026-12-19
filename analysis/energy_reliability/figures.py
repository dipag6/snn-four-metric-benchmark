"""Figures for the energy-reliability paper, drawn from reliability.json and the records (static PNG, light)."""
import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_REPO = _os.path.abspath(_os.path.join(_HERE, '..', '..'))
_OUT = _os.path.join(_HERE, 'output')
import json
import math
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, _HERE)
from load import load, e_q

O = json.load(open(_os.path.join(_OUT, 'reliability.json')))
OUTDIR = sys.argv[1] if len(sys.argv) > 1 else _os.path.join(_HERE, 'figures')
S1, S2, S3 = '#257de0', '#f47230', '#00b894'      # validated slots 1-3 (light)
INK, INK2, GRID = '#191919', '#666666', '#e6e6e6'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8.5, 'axes.edgecolor': INK2, 'axes.labelcolor': INK,
                     'xtick.color': INK2, 'ytick.color': INK2, 'axes.linewidth': 0.6, 'xtick.major.width': 0.6,
                     'ytick.major.width': 0.6, 'legend.frameon': False})


def tidy(ax):
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(axis='y', color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


# ------------------------------------------------------------------ Fig. 1 crossover per network, STBP T = 4
LAB = {'mnist': 'MNIST', 'fmnist': 'Fashion-\nMNIST', 'kmnist': 'KMNIST', 'nmnist': 'N-MNIST', 'cifar10': 'CIFAR-10',
       'cifar100': 'CIFAR-100'}
head = O['q1_headline'][:6]
q5 = {r['dataset']: r for r in O['q5'] if r['T'] == 4}
fig, ax = plt.subplots(figsize=(6.3, 3.0), dpi=300)
ax.axhspan(0.9, 1.89, color='#f2f2f2', zorder=0)
ax.text(5.45, 1.86, 'range of published constants,\n0.9 to 1.89 pJ per SOP', ha='right', va='top', color=INK2, fontsize=7.5)
for i, h in enumerate(head):
    xs = h['per_network']
    jit = np.linspace(-0.12, 0.12, len(xs))
    ax.scatter(i + jit - 0.12, xs, s=16, color=S1, edgecolor='white', linewidth=0.5, zorder=3,
               label='each network (published count)' if i == 0 else None)
    ax.errorbar(i + 0.12, h['mean'], yerr=h['half'], fmt='o', ms=3.5, color=INK, ecolor=INK, elinewidth=0.9,
                capsize=2.5, zorder=4, label='mean and 95% interval' if i == 0 else None)
    c = q5[h['dataset']]
    ax.scatter(i + 0.34, c['x_asym'], marker='D', s=20, facecolor='white', edgecolor=S2, linewidth=1.3, zorder=4,
               label='mean, padding-corrected count' if i == 0 else None)
ax.set_xticks(range(len(head)))
ax.set_xticklabels([LAB[h['dataset']] + f"\n(n = {h['n']})" for h in head])
ax.set_ylabel('crossover (pJ per SOP)')
ax.set_ylim(0.3, 2.0)
ax.set_xlim(-0.6, 5.6)
tidy(ax)
ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=7.5, handletextpad=0.3, columnspacing=1.2)
fig.tight_layout()
fig.savefig(f'{OUTDIR}/fig1_crossover_spread.png')
plt.close(fig)

# ------------------------------------------------------------------ Fig. 2 G2 screen reliability
rng = np.random.default_rng(20261219)
sig = np.arange(0.2, 5.01, 0.05)
p3 = 1 - np.exp(-1 / sig ** 2)
pesc = []
for s in sig:
    x = rng.normal(0, s, size=(100000, 5))
    s3 = x[:, :3].std(axis=1, ddof=1)
    s5 = x.std(axis=1, ddof=1)
    pesc.append(np.mean((s3 < 1) | ((s3 >= 1) & (s5 < 1))))
fig, ax = plt.subplots(figsize=(6.3, 2.9), dpi=300)
ax.axvline(1.0, color=INK2, linewidth=0.8, linestyle=(0, (3, 2)))
ax.text(1.03, 0.04, 'limit, 1 pp', color=INK2, fontsize=7.5)
ax.plot(sig, p3, color=S1, linewidth=2, label='three seeds (normal model)')
ax.plot(sig, pesc, color=S2, linewidth=2, linestyle=(0, (5, 2)), label='three, then five on escalation (normal model)')
cells = O['q4']
ax.scatter([c['sd'] for c in cells], [c['p_pass'] for c in cells], marker='s', s=18, color=S3, edgecolor='white',
           linewidth=0.5, zorder=4, label='Fashion-MNIST cells, 15 networks each (all subsets)')
ax.set_xlabel('across-seed standard deviation of accuracy (pp)')
ax.set_ylabel('probability the screen passes')
ax.set_xlim(0.2, 5.0)
ax.set_ylim(-0.02, 1.04)
tidy(ax)
ax.legend(loc='upper right', fontsize=7.5)
fig.tight_layout()
fig.savefig(f'{OUTDIR}/fig2_g2_screen.png')
plt.close(fig)

# ------------------------------------------------------------------ Fig. 3 membrane-state allowance per seed
R = load(_REPO)
rs = sorted([r for r in R if r['grid'] == 'results/primary_rtx5070' and r['method'] == 'stbp' and r['T'] == 4],
            key=lambda r: r['seed'])
S_SITES, A_ACC, T = 37760, 47178, 4
den = 2 * T * S_SITES - A_ACC
eac = np.linspace(0.8, 1.25, 200)
fig, ax = plt.subplots(figsize=(6.3, 2.9), dpi=300)
ax.axhline(0, color=INK2, linewidth=0.8)
for r, col, ls in zip(rs, (S1, S2, S3), ('-', (0, (5, 2)), (0, (1.5, 1.5)))):
    y = (e_q(r) - r['n_sop'] * eac) / den
    ax.plot(eac, y, color=col, linewidth=2, linestyle=ls)
    off = {42: 0.0, 789: -0.06, 123: -0.02}[r['seed']]
    ax.text(eac[-1] + 0.005, y[-1] + off, f"seed {r['seed']}", color=INK, fontsize=7.5, va='center')
ym = (e_q(rs[0]) - np.mean([r['n_sop'] for r in rs]) * eac) / den
ax.plot(eac, ym, color=INK, linewidth=1.0, label='mean operation count of the three')
ax.legend(loc='upper right', fontsize=7.5)
for e in (0.9, 1.1):
    ax.axvline(e, color=GRID, linewidth=0.8, zorder=0)
ax.set_xlabel('energy of one synaptic operation (pJ)')
ax.set_ylabel('largest affordable state access (pJ)')
ax.set_xlim(0.8, 1.33)
tidy(ax)
fig.tight_layout()
fig.savefig(f'{OUTDIR}/fig3_membrane_allowance.png')
plt.close(fig)
print('figures written to', OUTDIR)
