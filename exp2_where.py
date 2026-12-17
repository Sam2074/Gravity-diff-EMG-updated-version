import os
import sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from paths import EXP2, RAW
"""Where the departures from gravity-linear behaviour occur (Section 3.4, Figure 5).

Applies the shared / individual / noise split of Eq. 12 at every muscle and time point,
averages it in 10%-of-stride bins (participant means per gait), tests whether the
individual component is concentrated by muscle and by phase, and compares the shared
share between support muscles (VL, GM, SO) and swing-control muscles (ST, BF, TA).
Also reports when each leg's VL and TA peak, which locates the start of the stride cycle.
Writes individuality_by_muscle_phase.csv, shared_share_support_vs_swing.csv,
activation_peaks_by_set.csv and figs/fig_where.png.
"""
import os
import numpy as np, pandas as pd
from scipy.stats import friedmanchisquare, spearmanr, wilcoxon
from exp2_common import load, build_sets, W_LIN

NB = 10
EDGES = np.linspace(0, 256, NB + 1).astype(int)
GN = {"W": "Walking", "R": "Running", "S": "Skipping"}


def lin_of(d):
    return d["Mo"].mean(0) + W_LIN * (d["E"].mean(0) - d["Mo"].mean(0))


def binned(a):
    return np.stack([np.nanmean(a[:, EDGES[i]:EDGES[i + 1]], axis=1) for i in range(NB)], axis=1)


def compute():
    X, M, ch = load(); S = build_sets(X, M, ch); sids = sorted(S)
    maps = {}
    for s in sids:
        d = S[s]; p, g, mk = d["participant"], d["gait"], d["mask"]
        r = d["Ma"].mean(0) - lin_of(d)
        acc = np.zeros((12, 256)); cnt = np.zeros(12)
        for t in sids:
            dt = S[t]
            if dt["participant"] != p and dt["gait"] == g:
                m = dt["mask"]; acc[m] += (dt["Ma"].mean(0) - lin_of(dt))[m]; cnt[m] += 1
        rbar = acc / np.maximum(cnt, 1)[:, None]
        Ma = d["Ma"]; A, B = Ma[0::2].mean(0), Ma[1::2].mean(0)
        tot = r ** 2; after = (r - rbar) ** 2; noise = (A - B) ** 2 / 4
        comp = {"total": tot, "shared": tot - after, "individual": after - noise, "noise": noise,
                "act": 0.5 * (d["E"].mean(0) + d["Mo"].mean(0))}
        maps[s] = dict(participant=p, gait=g, **{k: np.where(mk[:, None], v, np.nan) for k, v in comp.items()})

    # check against the published per-set decomposition (Eq. 12)
    SM = pd.DataFrame([dict(participant=v["participant"], gait=v["gait"],
                            **{k: float(np.nanmean(v[k])) for k in ["total", "shared", "individual", "noise"]}) for v in maps.values()])
    DC = pd.read_csv(f"{EXP2}/decomposition_by_set.csv")
    k4 = ["total", "shared", "individual", "noise"]
    diff = np.nanmax(np.abs(SM.groupby(["participant", "gait"])[k4].mean().sort_index().values
                            - DC.groupby(["participant", "gait"])[k4].mean().sort_index().values))
    print(f"check against decomposition_by_set.csv: max |difference| = {diff:.1e}")

    P = {}
    for g in "WRS":
        ps = sorted({maps[s]["participant"] for s in sids if maps[s]["gait"] == g})
        P[g] = {k: np.stack([np.nanmean(np.stack([binned(maps[s][k]) for s in sids
                                                   if maps[s]["gait"] == g and maps[s]["participant"] == p]), axis=0) for p in ps])
                for k in ["total", "shared", "individual", "noise", "act"]}
        P[g]["parts"] = ps
    mus = [c.replace("LEAD_", "Lead ").replace("TRAIL_", "Trail ") for c in ch]

    rows = []
    for g in "WRS":
        D = P[g]; ind = D["individual"]
        ind_m = np.nanmean(ind, 2); ind_p = np.nanmean(ind, 1); ok = ~np.isnan(ind_m).any(1)
        fm = friedmanchisquare(*ind_m[ok].T); fp = friedmanchisquare(*ind_p.T)
        rho = spearmanr(np.nanmean(ind, 0).ravel(), np.nanmean(D["act"], 0).ravel() ** 2, nan_policy="omit")[0]
        print(f"{GN[g]}: individual by muscle Friedman chi2={fm.statistic:.1f}, p={fm.pvalue:.2g} (n={ok.sum()} complete); "
              f"by phase chi2={fp.statistic:.1f}, p={fp.pvalue:.2g} (n={ind.shape[0]}); Spearman with activity^2 rho={rho:.2f}")
        for i in range(12):
            for b in range(NB):
                rows.append(dict(gait=GN[g], muscle=mus[i], phase_pct=f"{10*b}-{10*b+10}",
                                 individual=np.nanmean(ind[:, i, b]), shared=np.nanmean(D["shared"][:, i, b]),
                                 total=np.nanmean(D["total"][:, i, b]), noise=np.nanmean(D["noise"][:, i, b]),
                                 activity=np.nanmean(D["act"][:, i, b]), n_participants=int((~np.isnan(ind[:, i, b])).sum())))
    pd.DataFrame(rows).to_csv(f"{EXP2}/individuality_by_muscle_phase.csv", index=False)

    SUP = [i for i, c in enumerate(ch) if c.split("_")[1] in ("VL", "GM", "SO")]
    SWG = [i for i, c in enumerate(ch) if c.split("_")[1] in ("ST", "BF", "TA")]
    rng = np.random.default_rng(2026); res = []
    for g in "WRS":
        sh = np.nanmean(P[g]["shared"], 2); tot = np.nanmean(P[g]["total"], 2)
        a = np.nansum(sh[:, SUP], 1) / np.nansum(tot[:, SUP], 1); b = np.nansum(sh[:, SWG], 1) / np.nansum(tot[:, SWG], 1)
        w = wilcoxon(a, b); bs = []
        for _ in range(10000):
            k = rng.integers(0, len(a), len(a))
            bs.append([np.nansum(sh[k][:, SUP]) / np.nansum(tot[k][:, SUP]), np.nansum(sh[k][:, SWG]) / np.nansum(tot[k][:, SWG])])
        bs = np.array(bs); ci = np.percentile(bs, [2.5, 97.5], axis=0); dci = np.percentile(bs[:, 0] - bs[:, 1], [2.5, 97.5])
        pt = [np.nansum(sh[:, SUP]) / np.nansum(tot[:, SUP]), np.nansum(sh[:, SWG]) / np.nansum(tot[:, SWG])]
        res.append(dict(gait=GN[g], n=len(a), shared_support=pt[0], ci_support_lo=ci[0, 0], ci_support_hi=ci[1, 0],
                        shared_swing=pt[1], ci_swing_lo=ci[0, 1], ci_swing_hi=ci[1, 1], diff=pt[0] - pt[1],
                        diff_lo=dci[0], diff_hi=dci[1], n_support_gt=int((a > b).sum()), wilcoxon_p=w.pvalue))
        if g == "S":
            for leg in ("LEAD", "TRAIL"):
                idx = [i for i, c in enumerate(ch) if c.startswith(leg)]
                print(f"Skipping {leg.lower()} leg: shared share {np.nansum(sh[:, idx]) / np.nansum(tot[:, idx]) * 100:.1f}%")
    R = pd.DataFrame(res); R.to_csv(f"{EXP2}/shared_share_support_vs_swing.csv", index=False)
    print(R.assign(**{c: (R[c] * 100).round(1) for c in R.columns if c.startswith(("shared", "ci_", "diff"))}).to_string(index=False))

    side = M.groupby("set_id").lead_side.first(); pk_rows = []
    for s, d in S.items():
        A_ = 0.5 * (d["E"].mean(0) + d["Mo"].mean(0))
        pk = lambda c: (100 * np.argmax(A_[ch.index(c)]) / 256) if d["mask"][ch.index(c)] else np.nan
        pk_rows.append(dict(set_id=s, participant=d["participant"], gait=GN[d["gait"]], lead_side=side[s],
                            lead_VL=pk("LEAD_VL"), trail_VL=pk("TRAIL_VL"), lead_TA=pk("LEAD_TA"), trail_TA=pk("TRAIL_TA")))
    PK = pd.DataFrame(pk_rows); PK.to_csv(f"{EXP2}/activation_peaks_by_set.csv", index=False)
    print("median activation peak (% of stride):\n", PK.groupby("gait")[["lead_VL", "trail_VL", "lead_TA", "trail_TA"]].median().round(0).to_string())
    return P, R, ch


def figure(P, R, ch):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm
    from matplotlib.lines import Line2D
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
                         "legend.fontsize": 8, "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titlelocation": "left", "xtick.direction": "out", "ytick.direction": "out",
                         "savefig.dpi": 400, "savefig.bbox": "tight", "pdf.fonttype": 42, "ps.fonttype": 42})
    INK = "#191919"; GC = {"W": "#257de0", "R": "#00b894", "S": "#f47230"}
    ORDER = ["VL", "GM", "SO", "ST", "BF", "TA"]
    rows = [ch.index(f"{leg}_{m}") for leg in ("LEAD", "TRAIL") for m in ORDER]
    ylab = [f"{leg} {m}" for leg in ("Lead", "Trail") for m in ORDER]
    SUP = [i for i, c in enumerate(ch) if c.split("_")[1] in ("VL", "GM", "SO")]
    SWG = [i for i, c in enumerate(ch) if c.split("_")[1] in ("ST", "BF", "TA")]
    ind = {g: np.nanmean(P[g]["individual"], 0)[rows] for g in "WRS"}; sh = {g: np.nanmean(P[g]["shared"], 0)[rows] for g in "WRS"}
    VI, VS = 2.0, 1.0; ext = [0, 100, 12, 0]
    fig = plt.figure(figsize=(6.4, 5.4))
    gL = fig.add_gridspec(2, 4, left=0.17, right=0.60, top=0.93, bottom=0.12, width_ratios=[1, 1, 1, 0.07], wspace=0.14, hspace=0.30)
    gR = fig.add_gridspec(1, 1, left=0.80, right=0.995, top=0.85, bottom=0.25)
    axI = [fig.add_subplot(gL[0, j]) for j in range(3)]; axS = [fig.add_subplot(gL[1, j]) for j in range(3)]
    caxI, caxS = fig.add_subplot(gL[0, 3]), fig.add_subplot(gL[1, 3]); axC = fig.add_subplot(gR[0, 0])
    for j, g in enumerate("WRS"):
        for ax, M_, kw in [(axI[j], ind[g], dict(cmap="magma_r", vmin=0, vmax=VI)),
                           (axS[j], sh[g], dict(cmap="RdBu_r", norm=TwoSlopeNorm(0, -VS, VS)))]:
            im = ax.imshow(M_, aspect="auto", extent=ext, interpolation="nearest", **kw)
            ax.axhline(6, color="white", lw=1.5)
            ax.set_xticks([0, 50, 100]); ax.set_yticks(np.arange(12) + 0.5)
            ax.set_yticklabels(ylab if j == 0 else []); ax.tick_params(length=2)
            for s_ in ax.spines.values(): s_.set_visible(False)
            if ax is axI[j]: imI = im
            else: imS = im
        axI[j].set_title(GN[g], color=GC[g], loc="left"); axI[j].set_xticklabels([])
        lab = axS[j].set_xticklabels(["0", "50", "100"]); lab[0].set_ha("left"); lab[2].set_ha("right")
    axS[1].set_xlabel("Stride cycle (%)")
    fig.colorbar(imI, cax=caxI, extend="max", ticks=[0, 1, 2]).set_label("Individual (MS)", labelpad=3)
    fig.colorbar(imS, cax=caxS, extend="both", ticks=[-1, 0, 1]).set_label("Shared (MS)", labelpad=3)
    for ax_, t in [(axI[0], "Individual component"), (axS[0], "Shared component")]:
        ax_.text(-0.86, 0.5, t, transform=ax_.transAxes, rotation=90, va="center", ha="center")
    for ax_, L, dx in [(axI[0], "A", -1.0), (axS[0], "B", -1.0)]:
        ax_.text(dx, 1.02, L, transform=ax_.transAxes, va="bottom", ha="left", fontweight="bold", fontsize=11)
    Rg = R.set_index("gait")
    for i, g in enumerate("WRS"):
        s_ = np.nanmean(P[g]["shared"], 2); t_ = np.nanmean(P[g]["total"], 2)
        a_ = np.nansum(s_[:, SUP], 1) / np.nansum(t_[:, SUP], 1) * 100; b_ = np.nansum(s_[:, SWG], 1) / np.nansum(t_[:, SWG], 1) * 100
        for u, v in zip(a_, b_): axC.plot([i - 0.17, i + 0.17], [u, v], color=GC[g], lw=0.6, alpha=0.45, zorder=1)
        axC.scatter([i - 0.17] * len(a_), a_, s=12, color=GC[g], zorder=3)
        axC.scatter([i + 0.17] * len(b_), b_, s=12, facecolor="white", edgecolor=GC[g], lw=0.9, zorder=3)
        r_ = Rg.loc[GN[g]]
        for x, m, lo, hi, fc in [(i - 0.40, r_.shared_support, r_.ci_support_lo, r_.ci_support_hi, INK),
                                 (i + 0.40, r_.shared_swing, r_.ci_swing_lo, r_.ci_swing_hi, "white")]:
            axC.errorbar(x, 100 * m, yerr=[[100 * (m - lo)], [100 * (hi - m)]], fmt="D", ms=4.5, mfc=fc, mec=INK,
                         color=INK, lw=1.0, capsize=0, zorder=4)
    axC.axhline(0, color="#8a8a8a", lw=0.7, ls=(0, (3, 2)), zorder=0)
    axC.set_xticks([0, 1, 2]); axC.set_xticklabels(["Walk", "Run", "Skip"])
    for t, g in zip(axC.get_xticklabels(), "WRS"): t.set_color(GC[g])
    axC.set_xlim(-0.62, 2.62); axC.set_ylabel("Shared share of residual (%)", labelpad=2)
    axC.set_title("Shared response sits\nin support muscles\nin walking and skipping", loc="left")
    axC.legend(handles=[Line2D([], [], marker="o", ls="", color="#555555", ms=4, label="Support (VL, GM, SO)"),
                        Line2D([], [], marker="o", ls="", mfc="white", mec="#555555", ms=4, label="Swing (ST, BF, TA)")],
               loc="upper left", bbox_to_anchor=(-0.38, -0.08), handletextpad=0.2, borderaxespad=0.0)
    axC.text(-0.45, 1.02, "C", transform=axC.transAxes, va="bottom", ha="left", fontweight="bold", fontsize=11)
    return fig


if __name__ == "__main__":
    P, R, ch = compute()
    fig = figure(P, R, ch)
    os.makedirs(f"{EXP2}/figs", exist_ok=True)
    fig.savefig(f"{EXP2}/figs/fig_where.png")
    print("wrote figs/fig_where.png")
