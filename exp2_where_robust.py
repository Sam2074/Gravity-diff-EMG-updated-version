import os
import sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from paths import EXP2, RAW
"""Robustness of the support- versus swing-control-muscle comparison (Section 3.4; Supplementary Table S14).

Repeats the shared-share comparison of exp2_where.py with other bin widths, without binning,
for each leg separately, with peak or no amplitude normalization, leaving out each participant
in turn, and over all 20 divisions of the six muscles into two groups of three.
Writes robustness_support_vs_swing.csv and robustness_all_muscle_splits.csv.
"""
import itertools
import numpy as np, pandas as pd
from scipy.stats import wilcoxon, friedmanchisquare
from exp2_common import load, build_sets, W_LIN

X, M, ch = load(); S0 = build_sets(X, M, ch); sids = sorted(S0)
GN = {"W": "Walking", "R": "Running", "S": "Skipping"}
MT = [c.split("_")[1] for c in ch]; LEG = [c.split("_")[0] for c in ch]


def renorm(mode):
    out = {}
    for s, d in S0.items():
        raw = {k: d[k] * d["scale"][None, :, None] for k in ("E", "Mo", "Ma")}
        if mode == "mean": sc = d["scale"]
        elif mode == "peak": sc = (0.5 * (raw["E"].mean(0) + raw["Mo"].mean(0))).max(1)
        elif mode == "none": sc = np.ones(12)
        out[s] = dict(d, **{k: v / sc[None, :, None] for k, v in raw.items()})
    return out


def pointwise(S):
    lin = lambda d: d["Mo"].mean(0) + W_LIN * (d["E"].mean(0) - d["Mo"].mean(0))
    maps = {}
    for s in sids:
        d = S[s]; p, g, mk = d["participant"], d["gait"], d["mask"]
        r = d["Ma"].mean(0) - lin(d); acc = np.zeros((12, 256)); cnt = np.zeros(12)
        for t in sids:
            dt = S[t]
            if dt["participant"] != p and dt["gait"] == g:
                m = dt["mask"]; acc[m] += (dt["Ma"].mean(0) - lin(dt))[m]; cnt[m] += 1
        rbar = acc / np.maximum(cnt, 1)[:, None]; A, B = d["Ma"][0::2].mean(0), d["Ma"][1::2].mean(0)
        tot = r ** 2; after = (r - rbar) ** 2
        maps[s] = dict(p=p, g=g, total=np.where(mk[:, None], tot, np.nan), shared=np.where(mk[:, None], tot - after, np.nan),
                       individual=np.where(mk[:, None], after - (A - B) ** 2 / 4, np.nan))
    return maps


def per_participant(maps, g, nb):
    ed = None if nb is None else np.linspace(0, 256, nb + 1).astype(int)
    def b(a): return a if ed is None else np.stack([np.nanmean(a[:, ed[i]:ed[i + 1]], 1) for i in range(nb)], 1)
    ps = sorted({v["p"] for v in maps.values() if v["g"] == g})
    return ps, {k: np.stack([np.nanmean(np.stack([b(v[k]) for v in maps.values() if v["g"] == g and v["p"] == p]), 0) for p in ps])
                for k in ("total", "shared", "individual")}


def compare(D, A_idx, B_idx, rng, nboot=10000, keep=None):
    sh = np.nanmean(D["shared"], 2); tot = np.nanmean(D["total"], 2)
    if keep is not None: sh, tot = sh[keep], tot[keep]
    a = np.nansum(sh[:, A_idx], 1) / np.nansum(tot[:, A_idx], 1); b = np.nansum(sh[:, B_idx], 1) / np.nansum(tot[:, B_idx], 1)
    res = dict(support=np.nansum(sh[:, A_idx]) / np.nansum(tot[:, A_idx]), swing=np.nansum(sh[:, B_idx]) / np.nansum(tot[:, B_idx]),
               n=len(a), n_gt=int((a > b).sum()), p=wilcoxon(a, b).pvalue)
    res["diff"] = res["support"] - res["swing"]
    if nboot:
        bs = []
        for _ in range(nboot):
            k = rng.integers(0, len(a), len(a))
            bs.append(np.nansum(sh[k][:, A_idx]) / np.nansum(tot[k][:, A_idx]) - np.nansum(sh[k][:, B_idx]) / np.nansum(tot[k][:, B_idx]))
        res["lo"], res["hi"] = np.percentile(bs, [2.5, 97.5])
    return res


SUP = [i for i in range(12) if MT[i] in ("VL", "GM", "SO")]; SWG = [i for i in range(12) if MT[i] in ("ST", "BF", "TA")]
rng = np.random.default_rng(2026); rows = []
maps_by_norm = {m: pointwise(renorm(m)) for m in ("mean", "peak", "none")}
for g in "WRS":
    for label, norm, nb, A_, B_ in [("main (10% bins)", "mean", 10, SUP, SWG), ("5% bins", "mean", 20, SUP, SWG), ("20% bins", "mean", 5, SUP, SWG),
                                    ("no binning", "mean", None, SUP, SWG),
                                    ("leading leg only", "mean", 10, [i for i in SUP if LEG[i] == "LEAD"], [i for i in SWG if LEG[i] == "LEAD"]),
                                    ("trailing leg only", "mean", 10, [i for i in SUP if LEG[i] == "TRAIL"], [i for i in SWG if LEG[i] == "TRAIL"]),
                                    ("peak normalization", "peak", 10, SUP, SWG), ("no normalization", "none", 10, SUP, SWG)]:
        ps, D = per_participant(maps_by_norm[norm], g, nb)
        rows.append(dict(gait=GN[g], variant=label, **compare(D, A_, B_, rng)))
Rb = pd.DataFrame(rows)[["gait", "variant", "support", "swing", "diff", "n", "n_gt", "p", "lo", "hi"]]
Rb.to_csv(f"{EXP2}/robustness_support_vs_swing.csv", index=False)
print(Rb.assign(**{c: (Rb[c] * 100).round(1) for c in ("support", "swing", "diff", "lo", "hi")}).round(3).to_string(index=False))

print("\nLeave one participant out (difference, points):")
for g in "WRS":
    ps, D = per_participant(maps_by_norm["mean"], g, 10)
    ds = [compare(D, SUP, SWG, rng, nboot=0, keep=[j for j in range(len(ps)) if j != i]) for i in range(len(ps))]
    print(f"  {GN[g]}: {min(x['diff'] for x in ds)*100:.1f} to {max(x['diff'] for x in ds)*100:.1f}; p {min(x['p'] for x in ds):.3f} to {max(x['p'] for x in ds):.3f}")

types = ["VL", "GM", "SO", "ST", "BF", "TA"]; split_rows = []
print("\nAll 20 three-versus-three divisions of the six muscles:")
for g in "WRS":
    ps, D = per_participant(maps_by_norm["mean"], g, 10); res = []
    for trio in itertools.combinations(types, 3):
        A_ = [i for i in range(12) if MT[i] in trio]; B_ = [i for i in range(12) if MT[i] not in trio]
        d = compare(D, A_, B_, rng, nboot=0)["diff"]; res.append((trio, d)); split_rows.append(dict(gait=GN[g], group=",".join(trio), diff=d))
    res.sort(key=lambda x: -x[1])
    print(f"  {GN[g]}: support grouping ranks {[t for t, _ in res].index(('VL', 'GM', 'SO')) + 1} of 20")
pd.DataFrame(split_rows).to_csv(f"{EXP2}/robustness_all_muscle_splits.csv", index=False)

print("\nShared share by muscle (both legs), %:")
for g in "WRS":
    ps, D = per_participant(maps_by_norm["mean"], g, 10); sh = np.nanmean(D["shared"], 2); tot = np.nanmean(D["total"], 2)
    print(f"  {GN[g]}:", ", ".join(f"{t} {np.nansum(sh[:, [i for i in range(12) if MT[i] == t]]) / np.nansum(tot[:, [i for i in range(12) if MT[i] == t]]) * 100:.0f}" for t in types))

print("\nIndividual component by phase, Friedman p (5 / 10 / 20 bins):")
for g in "WRS":
    out = []
    for nb in (5, 10, 20):
        ps, D = per_participant(maps_by_norm["mean"], g, nb); out.append(friedmanchisquare(*np.nanmean(D["individual"], 1).T).pvalue)
    print(f"  {GN[g]}: " + " / ".join(f"{x:.1g}" for x in out))
