"""Recompute the numbers the journal paper takes from the tier 2 records (v1.1).

Run from the repository root:   python tier2/analysis/reproduce_tier2.py
Needs only the Python standard library and scipy (pip install scipy).

Every number is computed from unrounded per-run records and rounded only when printed. The
sections follow the paper: Section 4 (quantisation depth against timestep count), Section 5.4
(average pooling), Section 5.5 (matched input code), Section 6.2 (longer windows), Section 7.1
(CIFAR-10), Section 7.2 (CIFAR-100, nine networks), Section 4.3 (Fashion-MNIST over fifteen
networks), Section 7.3 (the VGG-11 L x T matrix under both pooling rules) and Section 7.4 (the
pooling-stage dose test).
"""
import json
import statistics as st
import sys
from pathlib import Path

try:
    from scipy import stats
except ImportError:
    sys.exit("scipy is needed: pip install scipy")

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
PUB, NEW = ROOT / "results", ROOT / "results_v1_1"
S5 = [42, 123, 456, 789, 1337]
LS = TS = [2, 4, 8]
DS = {"mnist": "MNIST", "fmnist": "Fashion-MNIST", "kmnist": "KMNIST"}
m = st.mean


def J(p):
    return json.load(open(p))


def welch(a, b):
    va, vb = st.variance(a) / len(a), st.variance(b) / len(b)
    se = (va + vb) ** 0.5
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    d = m(a) - m(b)
    q = stats.t.ppf(0.975, df)
    p = 2 * stats.t.sf(abs(d / se), df)
    mw = stats.mannwhitneyu(a, b, alternative="two-sided", method="exact").pvalue
    return d, d - q * se, d + q * se, p, mw


def head(t):
    print(f"\n=== {t}")


# ------------------------------------------------------------------ Section 4
head("Section 4: L x T matrix on the five-seed grid sources (results_v1_1/lxt_cpu)")
cells = {}
for ds in DS:
    for L in LS:
        for T in TS:
            for enc in ("direct", "rate"):
                rs = [J(NEW / "lxt_cpu" / ds / f"qcfs_L{L}_T{T}_{enc}_s{s}.json") for s in S5]
                cells[ds, L, T, enc] = dict(acc=[r["accuracy"] for r in rs],
                                            src=m(r["source_ann_accuracy"] for r in rs))
for ds, name in DS.items():
    print(f"\n{name}: direct (loss) | rate        sources " +
          ", ".join(f"{cells[ds, L, L, 'direct']['src']:.2f}" for L in LS))
    for L in LS:
        row = []
        for T in TS:
            d, r = cells[ds, L, T, "direct"], cells[ds, L, T, "rate"]
            fl = lambda c: "†" if st.stdev(c["acc"]) >= 1.0 else ""
            row.append(f"L{L} T{T}: {m(d['acc']):.2f}±{st.stdev(d['acc']):.2f}{fl(d)} ({d['src'] - m(d['acc']):.2f}) | "
                       f"{m(r['acc']):.2f}±{st.stdev(r['acc']):.2f}{fl(r)}")
        print("   " + "   ".join(row))
# diagonal against the published grid
mx = max(abs(cells[ds, T, T, "direct"]["acc"][i] -
             J(PUB / "multidataset_rtx5070" / ds / f"qcfs_direct_T{T}_s{s}.json")["accuracy"])
         for ds in DS for T in TS for i, s in enumerate(S5))
print(f"\nDiagonal against results/multidataset_rtx5070 (direct): largest difference {mx:.2f} pp")
# the rule that held everywhere
short = [m(a - b for a, b in zip(cells[ds, L, T, "direct"]["acc"], cells[ds, L, L, "direct"]["acc"]))
         for ds in DS for L in LS for T in TS if T < L]
deeper = [m(cells[ds, L, T, "direct"]["acc"]) - m(cells[ds, T, T, "direct"]["acc"])
          for ds in DS for T in TS for L in LS if L > T]
longer = [m(a - b for a, b in zip(cells[ds, L, T, "direct"]["acc"], cells[ds, L, L, "direct"]["acc"]))
          for ds in DS for L in LS for T in TS if T > L]
print(f"Source run short (T < L) vs its own depth, same networks: {[round(x, 2) for x in short]}")
print(f"Deeper source (L > T) vs matched source at a fixed window: {[round(x, 2) for x in deeper]}")
print(f"Source run long (T > L) vs its own depth, same networks:   {[round(x, 2) for x in longer]}")

# ------------------------------------------------------------------ CIFAR-10 L x T (VGG-11)
head("CIFAR-10 L x T on VGG-11, three seeds, RTX 5070 (results_v1_1/cifar10_rtx5070_lxt; after v36)")
CL = NEW / "cifar10_rtx5070_lxt" / "cifar10"
CS = NEW / "cifar10_rtx5070_lxt_sources"
S3, TS4 = [42, 123, 789], [2, 4, 8, 16]
cc = {}
for L in LS:
    for T in TS4:
        for enc in ("direct", "rate"):
            rs = [J(CL / f"qcfs_L{L}_T{T}_{enc}_s{s}.json") for s in S3]
            cc[L, T, enc] = dict(acc=[r["accuracy"] for r in rs], src=m(r["source_ann_accuracy"] for r in rs),
                                 eth=m(r["n_sop"] * 0.9e-6 + r["n_mac_residue"] * 4.6e-6 for r in rs))
for enc in ("direct", "rate"):
    print(f"\n{enc} coding: mean ± s.d. (loss)       sources " +
          ", ".join(f"L{L} {cc[L, L, 'direct']['src']:.2f}" for L in LS))
    for L in LS:
        print(f"   L{L}: " + " | ".join(f"T{T} {m(cc[L, T, enc]['acc']):.2f}±{st.stdev(cc[L, T, enc]['acc']):.2f} "
                                     f"({cc[L, T, enc]['src'] - m(cc[L, T, enc]['acc']):.2f})" for T in TS4))
dg = max(abs(a - J(CS / f"qcfs_direct_T{L}_s{s}.json")["accuracy"])
         for L in LS for a, s in zip(cc[L, L, "direct"]["acc"], S3))
print(f"\nDiagonal against the training-time records (direct): largest difference {dg:.2f} pp")
for L in LS:
    pub = [J(PUB / "cifar10_l4" / f"qcfs_direct_T{L}_s{s}.json")["accuracy"] for s in S3]
    print(f"   L = T = {L}: {m(cc[L, L, 'direct']['acc']):.2f} here, {m(pub):.2f} in the published grid (same seeds)")
d = lambda L, T: cc[L, T, "direct"]["acc"]
for lab, pairs in (("run short (T < L) vs own depth", [(L, T) for L in LS for T in TS4 if T < L]),
                   ("run long (T > L) vs own depth", [(L, T) for L in LS for T in TS4 if T > L])):
    out = []
    for L, T in pairs:
        diff = [a - b for a, b in zip(d(L, T), d(L, L))]
        out.append(f"L{L}T{T} {m(diff):+.2f} (paired p={stats.ttest_rel(d(L, T), d(L, L)).pvalue:.3f}, "
                   f"{sum(x > 0 for x in diff)}/3 up)")
    print(f"{lab}: " + "; ".join(out))
print("deeper source vs matched at a fixed window: " + "; ".join(
    f"T{T} L{L} {m(d(L, T)) - m(d(T, T)):+.2f} (Welch p={stats.ttest_ind(d(L, T), d(T, T), equal_var=False).pvalue:.4f})"
    for T in TS4 for L in LS if L > T and T in LS))
for T in TS4:
    order = sorted(LS, key=lambda L: -m(d(L, T)))
    print(f"window T = {T}: sources ranked " + " > ".join(f"L{L} {m(d(L, T)):.2f}" for L in order) +
          f" | E_th (µJ) " + ", ".join(f"L{L} {cc[L, T, 'direct']['eth']:.1f}" for L in LS))

# ------------------------------------------------------------------ Section 5.4
head("Section 5.4 / Table 6: direct-coded loss under three pooling rules (pp)")
for ds, name in DS.items():
    out = {"Spike max": [], "Gated max": [], "Average": []}
    for T in TS:
        sp = [J(PUB / "multidataset_rtx5070" / ds / f"qcfs_direct_T{T}_s{s}.json") for s in S5]
        g = [J(PUB / "gatedpool_mnistfamily_l4" / f"{ds}_qcfs_direct_gated_T{T}_s{s}.json") for s in S5]
        av = [J(NEW / "avgpool" / ds / f"avgpool_qcfs_direct_T{T}_s{s}.json") for s in S5]
        src = m(r["source_ann_accuracy"] for r in sp)
        out["Spike max"].append(src - m(r["accuracy"] for r in sp))
        out["Gated max"].append(src - m(r["accuracy"] for r in g))
        out["Average"].append(m(r["source_ann_accuracy"] - r["accuracy"] for r in av))
    for k, v in out.items():
        print(f"{name:14s} {k:10s} " + "  ".join(f"{x:.2f}" for x in v) + f"   change {v[2] - v[0]:+.2f}")

# ------------------------------------------------------------------ Section 5.5
head("Section 5.5 / Table 7, T = 8 rows: paradigm gap, Welch 95 % interval, Mann-Whitney p")
for ds, name in DS.items():
    qs = [J(PUB / "multidataset_rtx5070" / ds / f"qcfs_direct_T8_s{s}.json")["accuracy"] for s in S5]
    qg = [J(PUB / "gatedpool_mnistfamily_l4" / f"{ds}_qcfs_direct_gated_T8_s{s}.json")["accuracy"] for s in S5]
    for lab, path in (("rate-coded input", PUB / "multidataset_rtx5070" / ds),
                      ("direct-coded input", NEW / "stbp_direct" / ds)):
        a = [J(path / f"stbp_T8_s{s}.json")["accuracy"] for s in S5]
        w1, w2 = welch(a, qs), welch(a, qg)
        print(f"{name:14s} {lab:18s} STBP {m(a):.2f} | spike gap {w1[0]:.2f} [{w1[1]:.2f}, {w1[2]:.2f}] "
              f"| gated gap {w2[0]:.2f} [{w2[1]:.2f}, {w2[2]:.2f}] MW p={w2[4]:.3f} | share {100 * (1 - w2[0] / w1[0]):.0f} %")

# ------------------------------------------------------------------ Section 6.2
head("Section 6.2: longer windows on the L = 8 sources (results_v1_1/windows_cpu)")
for ds, enc, T in (("mnist", "direct", 64), ("fmnist", "rate", 16), ("fmnist", "rate", 32), ("fmnist", "rate", 64)):
    rs = [J(NEW / "windows_cpu" / ds / f"qcfs_L8_T{T}_{enc}_s{s}.json") for s in S5]
    a = [r["accuracy"] for r in rs]
    print(f"{DS[ds]} {enc} T = {T}: {m(a):.2f} % (range {min(a):.2f}-{max(a):.2f}), "
          f"sources {m(r['source_ann_accuracy'] for r in rs):.2f} %")

# ------------------------------------------------------------------ Section 7.1
head("Section 7.1 / Tables 10 and 11: CIFAR-10")
C10 = PUB / "cifar10_l4"
gated = {}
for T in TS:
    nets = []
    for s in S5:
        g = C10 / "gatedpool" / f"qcfs_direct_gated_T{T}_s{s}.json"
        if g.exists():
            sp = J(C10 / f"qcfs_direct_T{T}_s{s}.json")
            nets.append((sp["source_ann_accuracy"], sp["accuracy"], J(g)["accuracy"]))
    for T_r, s_r in ((2, 789), (8, 1337)):          # the two retrained networks
        if T == T_r:
            d = NEW / "cifar10_l4_retrained"
            sp = J(d / "spike_reeval" / f"qcfs_direct_T{T}_s{s_r}.json")
            nets.append((sp["source_ann_accuracy"], sp["accuracy"],
                         J(d / "gatedpool" / f"qcfs_direct_gated_T{T}_s{s_r}.json")["accuracy"]))
    src = m(n[0] for n in nets)
    ls_, lg_ = m(n[0] - n[1] for n in nets), m(n[0] - n[2] for n in nets)
    gated[T] = [n[2] for n in nets]
    print(f"T = {T}: {len(nets)} networks, source {src:.2f}, loss spike {ls_:.2f}, loss gated {lg_:.2f}, "
          f"recovered {ls_ - lg_:.2f}; gated accuracy {m(gated[T]):.2f} ± {st.stdev(gated[T]):.2f}")
stbp = {}
for T in (4, 8, 16):
    a = [J(C10 / f"stbp_T{T}_s{s}.json")["accuracy"] for s in (42, 123, 789)]
    for d in ("cifar10_t4_stbp_seeds", "cifar10_rtx5070_stbp_seeds"):
        for s in (456, 1337):
            p = NEW / d / f"stbp_T{T}_s{s}.json"
            if p.exists():
                a.append(J(p)["accuracy"])
    stbp[T] = a
    print(f"Direct training T = {T}: {len(a)} seeds, {m(a):.2f} ± {st.stdev(a):.2f}")
w = welch(gated[8], stbp[16])
print(f"Gated T = 8 minus direct training T = 16: {w[0]:+.2f} pp [{w[1]:.2f}, {w[2]:.2f}], "
      f"Welch p = {w[3]:.4f}, Mann-Whitney p = {w[4]:.4f}")

# ------------------------------------------------------------------ Section 7.2
head("Section 7.2 / Table 13: CIFAR-100, both rules on all nine networks (four original, five retrained)")
C100 = {"original": NEW / "cifar100_l4_gated", "retrained": NEW / "cifar100_rtx5070_gated"}
nets = [(2, 42, "original"), (2, 123, "original"), (2, 789, "retrained"), (4, 42, "retrained"),
        (4, 123, "retrained"), (4, 789, "retrained"), (8, 42, "original"), (8, 123, "original"), (8, 789, "retrained")]
c100 = {}
for T, s, kind in nets:
    sp = J(C100[kind] / "spike_reeval" / f"qcfs_direct_T{T}_s{s}.json")
    g = J(C100[kind] / "gatedpool" / f"qcfs_direct_gated_T{T}_s{s}.json")
    c100.setdefault(T, []).append((sp["source_ann_accuracy"], sp["accuracy"], g["accuracy"]))
    print(f"T = {T} s{s} ({kind}): source {sp['source_ann_accuracy']:.2f}, spike max {sp['accuracy']:.2f}, "
          f"gated {g['accuracy']:.2f}, gain {g['accuracy'] - sp['accuracy']:+.2f}")
s16 = [J(PUB / "cifar100_l4" / f"stbp_T16_s{s}.json")["accuracy"] for s in (42, 123, 789)]
for T, rs in sorted(c100.items()):
    gain = m(r[2] - r[1] for r in rs); loss = m(r[0] - r[1] for r in rs); g = [r[2] for r in rs]
    w = welch(g, s16)
    print(f"T = {T}: mean gain {gain:+.2f}, share of the spike-max loss removed {100 * gain / loss:.0f} % of {loss:.2f}; "
          f"gated {m(g):.2f} ± {st.stdev(g):.2f} vs direct training T = 16 {m(s16):.2f}: {w[0]:+.2f} pp, Welch p = {w[3]:.3f}")

# ------------------------------------------------------------------ Section 4.3, Fashion-MNIST with fifteen networks
head("Section 4.3: Fashion-MNIST L x T over fifteen networks (five grid sources + ten added)")
S10 = [7, 21, 99, 202, 314, 555, 1001, 2024, 2718, 3141]
F15 = lambda L, T: ([J(NEW / "lxt_cpu" / "fmnist" / f"qcfs_L{L}_T{T}_direct_s{s}.json")["accuracy"] for s in S5] +
                    [J(NEW / "fmnist_rtx5070_lxt" / "fmnist" / f"qcfs_L{L}_T{T}_direct_s{s}.json")["accuracy"] for s in S10])
for L in LS:
    print(f"   L{L}: " + " | ".join(f"T{T} {m(F15(L, T)):.2f} ± {st.stdev(F15(L, T)):.2f}" for T in TS))
for (L, a, b) in ((2, 4, 2), (4, 8, 4)):
    d = [x - y for x, y in zip(F15(L, a), F15(L, b))]
    print(f"L{L}: T{a} - T{b} {m(d):+.2f} (paired p = {stats.ttest_rel(F15(L, a), F15(L, b)).pvalue:.4f}, {sum(x > 0 for x in d)}/15 up)")
for (La, Lb, T) in ((2, 4, 4), (4, 8, 8)):
    w = welch(F15(La, T), F15(Lb, T))
    print(f"T{T}: L{La} - L{Lb} {w[0]:+.2f} (Welch p = {w[3]:.4f})")

# ------------------------------------------------------------------ Section 7.3 / Table 14, gated half
head("Section 7.3 / Table 14: the VGG-11 L x T sources under the gated rule (results_v1_1/cifar10_rtx5070_lxt_gated)")
CG = NEW / "cifar10_rtx5070_lxt_gated" / "cifar10"
spk = lambda L, T: cc[L, T, "direct"]["acc"]
ga = lambda L, T: [J(CG / f"qcfs_L{L}_T{T}_direct_gated_s{s}.json")["accuracy"] for s in S3]
for L in LS:
    print(f"   L{L}: " + " | ".join(f"T{T} {m(ga(L, T)):.2f} ± {st.stdev(ga(L, T)):.2f} "
                                 f"(spike {m(spk(L, T)):.2f}; recovery {m(ga(L, T)) - m(spk(L, T)):+.2f})" for T in TS4))
for L in LS:
    print(f"T8 L{L}: recovery {m(a - b for a, b in zip(ga(L, 8), spk(L, 8))):+.2f} (paired p = "
          f"{stats.ttest_rel(ga(L, 8), spk(L, 8)).pvalue:.4f}); loss after the gate "
          f"{m(J(CG / f'qcfs_L{L}_T8_direct_gated_s{s}.json')['source_ann_accuracy'] - x for s, x in zip(S3, ga(L, 8))):.2f}")
for La in (2, 4):
    w = welch(ga(La, 8), ga(8, 8))
    print(f"gated T8: L{La} - L8 {w[0]:+.2f} (Welch p = {w[3]:.4f})")
w = welch(ga(4, 16), stbp[16])
print(f"gated L4 T16 {m(ga(4, 16)):.2f} vs direct training T = 16 {m(stbp[16]):.2f}: {w[0]:+.2f} (Welch p = {w[3]:.2g})")

# ------------------------------------------------------------------ Section 7.4 / Table 15, dose test
head("Section 7.4 / Table 15: deepest k of five pooling stages max, the rest average, L = T = 8 (results_v1_1/cifar10_rtx5070_poolmix)")
PM = NEW / "cifar10_rtx5070_poolmix"
R = lambda k, rule, s: J(PM / f"poolmix_k{k}_{rule}_T8_s{s}.json")
lossk = lambda k, rule: [R(k, rule, s)["source_ann_accuracy"] - R(k, rule, s)["accuracy"] for s in S3]
for k in (0, 1, 3, 5):
    src = [R(k, "spike", s)["source_ann_accuracy"] for s in S3]
    print(f"k = {k} ({R(k, 'spike', 42)['pool_kinds']}): source {m(src):.2f} ± {st.stdev(src):.2f}, spike-max loss "
          f"{m(lossk(k, 'spike')):.2f}, gated loss {m(lossk(k, 'gated')):.2f}, recovered "
          f"{m(R(k, 'gated', s)['accuracy'] - R(k, 'spike', s)['accuracy'] for s in S3):.2f}")
for a, b in ((1, 0), (3, 1), (5, 3)):
    w = welch(lossk(a, "spike"), lossk(b, "spike"))
    print(f"spike-max loss k{a} - k{b}: {w[0]:+.2f} pp (Welch p = {w[3]:.3f})")
