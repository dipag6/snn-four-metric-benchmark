import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_REPO = _os.path.abspath(_os.path.join(_HERE, '..', '..'))
_OUT = _os.path.join(_HERE, 'output')
import json, glob, os, sys, collections
ROOT = sys.argv[1] if len(sys.argv) > 1 else _REPO
rows = collections.OrderedDict()
for base in ('results', 'results_v1_1'):
    for f in sorted(glob.glob(os.path.join(ROOT, base, '**', '*.json'), recursive=True)):
        name = os.path.basename(f)
        if name.startswith('_'):
            continue
        try:
            j = json.load(open(f))
        except Exception:
            continue
        if not isinstance(j, dict) or 'accuracy' not in j:
            continue
        d = os.path.relpath(os.path.dirname(f), ROOT)
        r = rows.setdefault(d, dict(n=0, keys=collections.Counter(), ds=set(), pw=set(), T=set(), L=set(), enc=set(), seeds=set(), dev=set()))
        r['n'] += 1
        for k in ('n_sop', 'n_mac_ann', 'n_mac_residue', 'spike_rate_per_layer', 'e_th_uj', 'e_si_uj', 'e_ann_uj', 'sop_breakdown', 'latency_gpu_ms'):
            if j.get(k) is not None: r['keys'][k] += 1
        r['ds'].add(j.get('dataset')); r['pw'].add(j.get('pathway')); r['T'].add(j.get('T'))
        r['L'].add(j.get('qcfs_levels', j.get('L'))); r['enc'].add(j.get('encoding')); r['seeds'].add(j.get('seed'))
        r['dev'].add(str(j.get('device_name', j.get('gpu_name', j.get('device', ''))))[:24])
tot = 0
for d, r in rows.items():
    tot += r['n']
    fmt = lambda s: ','.join(str(x) for x in sorted(s, key=lambda v: (v is None, str(v))))
    print(f"{d:58s} n={r['n']:4d} ds={fmt(r['ds'])} pw={fmt(r['pw'])} T={fmt(r['T'])} L={fmt(r['L'])} enc={fmt(r['enc'])} seeds={len(r['seeds'])} dev={fmt(r['dev'])}")
    print(f"{'':58s} fields: " + ', '.join(f'{k}:{v}' for k, v in r['keys'].items()))
print('TOTAL run records', tot)
