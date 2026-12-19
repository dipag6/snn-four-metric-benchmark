import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_REPO = _os.path.abspath(_os.path.join(_HERE, '..', '..'))
_OUT = _os.path.join(_HERE, 'output')
import sys, statistics as st, collections
sys.path.insert(0, _HERE)
from load import load, e_q, e_snn, crossover, g1, E_TH, E_SI
R = load(_REPO)
print('records loaded:', len(R))
c = collections.Counter((r['platform']) for r in R); print('platforms:', dict(c))
c = collections.Counter((r['dataset']) for r in R); print('datasets:', dict(c))
bad = [r['file'] for r in R if r['n_sop'] is None and r['method'] != 'ann']
print('non-ANN records without n_sop:', len(bad), bad[:5])
# n_mac consistency
mm = collections.Counter((r['dataset'], r['n_mac']) for r in R)
print('n_mac by dataset:', sorted(mm.items()))
def grp(grid, method, enc, T, pool='spike_max'):
    return [r for r in R if r['grid'] == grid and r['method'] == method and r['enc'] == enc and r['T'] == T and r['pool'] == pool]
print('\n== Table II (primary_rtx5070): mean N_SOP, E@0.9, E@1.89 (uJ)')
for (m, e, T) in [('stbp','rate',4),('stbp','rate',8),('stbp','rate',16),('qcfs','rate',2),('qcfs','rate',4),('qcfs','rate',8),('qcfs','direct',2),('qcfs','direct',4),('qcfs','direct',8)]:
    g = grp('results/primary_rtx5070', m, e, T)
    n = st.mean(r['n_sop'] for r in g)
    print(f'  {m:5s} {e:6s} T={T:2d} n={len(g)} N_SOP={n:,.0f}  E0.9={st.mean(e_snn(r,0.9) for r in g)/1e6:.3f}  E1.89={st.mean(e_snn(r,1.89) for r in g)/1e6:.3f}  acc={st.mean(r["acc"] for r in g):.2f}')
for grid in ['results/primary_rtx5070', 'results/replication_a100', 'results/t4_third_platform']:
    g = grp(grid, 'stbp', 'rate', 4)
    n = st.mean(r['n_sop'] for r in g)
    print(f'  crossover STBP T4 {grid}: E_q/mean N_SOP = {e_q(g[0])/n:.4f} pJ (n={len(g)})')
print('\n== Table III: N_SOP (M) and crossover of STBP T4; top-layer rate of STBP T16 and G1 at 1.89')
for ds, grid in [('mnist','results/primary_rtx5070'),('fmnist','results/multidataset_rtx5070/fmnist'),('kmnist','results/multidataset_rtx5070/kmnist'),('nmnist','results/multidataset_rtx5070/nmist'),('cifar10','results/cifar10_l4'),('cifar100','results/cifar100_l4'),('mnist','results/multidataset_rtx5070/mnist')]:
    g4 = grp(grid, 'stbp', 'rate', 4); g16 = grp(grid, 'stbp', 'rate', 16)
    n = st.mean(r['n_sop'] for r in g4)
    top = st.mean(max(r['rates'].values()) for r in g16)
    g1s = [g1(r, 1.89)[0] for r in g16]
    print(f'  {ds:8s} {grid:42s} seeds={len(g4)}/{len(g16)} Eq={e_q(g4[0])/1e6:.3f} NSOP={n/1e6:.2f}M  X={e_q(g4[0])/n:.3f}  top16={top:.3f}  G1@1.89 pass={g1s}')
