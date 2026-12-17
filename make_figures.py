"""Figures 1-8 of the manuscript (run after the analysis scripts; see README)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import EXP2, RAW
from paths import FIGS
from figstyle import apply_figure_style, panel_letter, goodness_arrow, save, check_and_save

os.makedirs(FIGS, exist_ok=True)

# ================= data: one set per participant and gait; Moon-Mars pattern similarity =================

import sys, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exp2_common import load, build_sets
X, M, ch = load(); S = build_sets(X, M, ch)
print(len(S), "sets;", ch[:6])

def gnorm_mean(A, mask):
    # gain-normalized mean pattern: each channel divided by its recording mean, 64 points
    m = A.mean(0)                                  # 12 x 256
    m = m / np.maximum(m.mean(1, keepdims=True), 1e-9)
    m = m.reshape(12, 64, 4).mean(2)
    m[~mask] = np.nan
    return m

# one set per participant per gait (walking: speed with more Mars strides), as in the identification analysis
pick = {}
for s, d in S.items():
    k = (d["gait"], d["participant"])
    if k not in pick or len(d["Ma"]) > len(S[pick[k]]["Ma"]): pick[k] = s

def corr(a, b):
    ok = ~np.isnan(a) & ~np.isnan(b); return np.corrcoef(a[ok], b[ok])[0, 1]

sim = {}
for g in "WRS":
    parts = sorted(p for (gg, p) in pick if gg == g)
    Mo = {p: gnorm_mean(S[pick[(g, p)]]["Mo"], S[pick[(g, p)]]["mask"]) for p in parts}
    Ma = {p: gnorm_mean(S[pick[(g, p)]]["Ma"], S[pick[(g, p)]]["mask"]) for p in parts}
    C = np.array([[corr(Ma[r].ravel(), Mo[c].ravel()) for c in parts] for r in parts])
    own_best = int(sum(np.argmax(C[i]) == i for i in range(len(parts))))
    diag = np.diag(C); off = C[~np.eye(len(parts), dtype=bool)]
    sim[g] = dict(parts=parts, C=C, own_best=own_best)
    print(g, "n", len(parts), "own Moon pattern most similar for", own_best, "of", len(parts),
          "| median r same person %.2f, different people %.2f" % (np.median(diag), np.median(off)))


# ================= Figure 1 =================

import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
from PIL import Image

# example walkers: first two (by identifier) whose Mars pattern is closest to their own Moon pattern
W = sim["W"]; ex = [p for i, p in enumerate(W["parts"]) if np.argmax(W["C"][i]) == i][:2]
print("example walkers:", ex)
pats = {}
for p in ex:
    d = S[pick[("W", p)]]
    pats[p] = [gnorm_mean(d[k], d["mask"]) for k in ("Mo", "Ma", "E")]

vmax = 3.0
names = {"W": "Walking", "R": "Running", "S": "Skipping"}
os.chdir(FIGS)

apply_figure_style(sizes=(10, 9, 8))
fig = plt.figure(figsize=(7.09, 6.0))
gs = fig.add_gridspec(2, 1, height_ratios=[1.1, 1.0], hspace=0.48)
top = gs[0].subgridspec(1, 2, width_ratios=[1.0, 2.0], wspace=0.30)
axA = fig.add_subplot(top[0]); axA.set_xlim(0, 1); axA.set_ylim(0, 1); axA.axis("off")
for lab, x in [("Moon\n0.17 g", 0.16), ("Mars\n0.38 g", 0.50), ("Earth\n1 g", 0.84)]:
    held = lab.startswith("Mars")
    axA.add_patch(FancyBboxPatch((x - 0.13, 0.55), 0.26, 0.31, boxstyle="round,pad=0.01,rounding_size=0.03",
                                 fc="#eeeeee" if held else "white", ec="#191919", lw=2.0 if held else 0.8))
    axA.text(x, 0.75 if held else 0.705, lab, ha="center", va="center", fontsize=9, fontweight="bold" if held else "normal")
axA.text(0.50, 0.605, "held out", ha="center", va="center", fontsize=8, style="italic")
for x0, x1 in [(0.295, 0.365), (0.705, 0.635)]:
    axA.annotate("", xy=(x1, 0.705), xytext=(x0, 0.705), arrowprops=dict(arrowstyle="-|>", lw=1.0, color="#191919"))
axA.text(0.50, 0.93, "same person, other levels", ha="center", va="center", fontsize=8)
axA.add_patch(FancyBboxPatch((0.20, 0.25), 0.60, 0.15, boxstyle="round,pad=0.01,rounding_size=0.03", fc="white", ec="#8a8a8a", lw=0.8))
axA.text(0.50, 0.325, "other people,\nall three levels", ha="center", va="center", fontsize=8)
axA.annotate("", xy=(0.50, 0.535), xytext=(0.50, 0.415), arrowprops=dict(arrowstyle="-|>", lw=1.0, color="#8a8a8a"))
axA.text(0.50, 0.0, "11 adults · walk, skip, run\n12 leg muscles", ha="center", va="bottom", fontsize=8, color="#444444")
axA.text(0.10, 1.10, "Study design", transform=axA.transAxes, fontsize=10, ha="left", va="bottom")

gB = top[1].subgridspec(2, 4, width_ratios=[1, 1, 1, 0.07], hspace=0.16, wspace=0.08)
for r, p in enumerate(ex):
    for c, (lev, P) in enumerate(zip(["Moon 0.17 g", "Mars 0.38 g", "Earth 1 g"], pats[p])):
        ax = fig.add_subplot(gB[r, c])
        im = ax.imshow(np.nan_to_num(P), aspect="auto", cmap="viridis", vmin=0, vmax=vmax, extent=[0, 100, 12, 0], interpolation="nearest")
        ax.axhline(6, color="white", lw=0.8); ax.set_xticks([0, 50, 100]); ax.set_yticks([])
        if r == 0: ax.set_title(lev, fontsize=9, loc="center"); ax.set_xticklabels([])
        else: ax.set_xticklabels(["0", "50", "100"] if c == 0 else ["", "", ""])
        if c == 0:
            ax.set_yticks([3, 9]); ax.set_yticklabels(["lead", "trail"], fontsize=8); ax.set_ylabel(f"Person {'AB'[r]}", fontsize=9)
        if r == 0 and c == 0: axB0 = ax
        if r == 1 and c == 1: ax.set_xlabel("Stride (%)", fontsize=9)
cax = fig.add_subplot(gB[:, 3]); cb = fig.colorbar(im, cax=cax); cb.set_label("Activation (× channel mean)", fontsize=8); cb.ax.tick_params(labelsize=8)
axB0.text(0, 1.30, "Each person keeps their own walking pattern across gravity", transform=axB0.transAxes, fontsize=10, ha="left", va="bottom")

gC = gs[1].subgridspec(1, 4, width_ratios=[1, 1, 1, 0.06], wspace=0.32)
for j, g in enumerate("WRS"):
    ax = fig.add_subplot(gC[j]); C = sim[g]["C"]; n = len(C)
    imc = ax.imshow(C, cmap="magma", vmin=0, vmax=1, interpolation="nearest")
    for i in range(n): ax.add_patch(Rectangle((i - 0.5, i - 0.5), 1, 1, fill=False, ec="white", lw=1.0))
    ax.set_xticks([]); ax.set_yticks([]); ax.set_xlabel("Moon pattern, person", fontsize=9)
    if j == 0: ax.set_ylabel("Mars pattern, person", fontsize=9); axC0 = ax
    ax.set_title(f"{names[g]}: {sim[g]['own_best']} of {n}", fontsize=9, loc="left")
cax2 = fig.add_subplot(gC[3]); cb2 = fig.colorbar(imc, cax=cax2); cb2.set_label("Pattern correlation (r)", fontsize=8); cb2.ax.tick_params(labelsize=8)
axC0.text(0, 1.16, "Mars pattern matches the same person's Moon pattern in walking and running, not in skipping",
          transform=axC0.transAxes, fontsize=10, ha="left", va="bottom")
panel_letter(axA, "A", case="upper", dx=-0.04, dy=1.10)
panel_letter(axB0, "B", case="upper", dx=-0.42, dy=1.30)
panel_letter(axC0, "C", case="upper", dx=-0.16, dy=1.16)

# Methods:
# 1. Experiment 2 strides (11 participants; walking, running, skipping at 0.17, 0.38 and 1 g), one matched set per participant and gait (walking: the speed with more 0.38 g strides).
# 2. Each recording's mean stride envelope (12 muscles x 256 points) was divided by each channel's mean over the stride (gain normalization) and averaged to 64 points; masked channels were left out.
# 3. Panel B shows two example walkers, the first two by identifier whose 0.38 g pattern correlated best with their own 0.17 g pattern; colour is clipped at 3x the channel mean.
# 4. Panel C: Pearson correlation between every participant's 0.38 g pattern (rows) and every participant's 0.17 g pattern (columns), over valid channels; white boxes mark the same person.
# 5. Panel C titles count participants whose 0.38 g pattern correlated best with their own 0.17 g pattern.
save(fig, "fig01_finding.png")


# ================= results used by Figures 3-7 =================

import glob, os
from exp2_common import W_LIN
EX = EXP2
P = pd.read_csv(f"{EX}/exp2_all_results_by_participant.csv").pivot(index="participant", columns="method", values="MAE")
print(sorted(P.columns))
LCp = pd.read_csv(f"{EX}/learning_curve_by_participant.csv"); LCs = pd.read_csv(f"{EX}/learning_curve_summary.csv").set_index("method")
DC = pd.read_csv(f"{EX}/decomposition_by_set.csv")
Rset = pd.read_csv(f"{EX}/exp2_all_results_by_set.csv")
SIG = pd.read_csv(f"{EX}/signature_controls.csv"); CG = pd.read_csv(f"{EX}/signature_crossgait.csv")
PH = pd.read_csv(f"{EX}/physio_channels_by_set.csv"); RZ = pd.read_csv(f"{EX}/exp2_realism_by_set.csv")
W_LOG = (np.log(0.38) - np.log(0.17)) / (-np.log(0.17))
dur = M.groupby(["set_id", "participant", "gait", "gravity"]).duration_s.mean().unstack().reset_index()
dur["dev"] = 1000 * (dur[0.38] - (dur[0.17] + W_LIN * (dur[1.0] - dur[0.17])))
dur["logdev"] = 1000 * ((dur[0.17] + W_LOG * (dur[1.0] - dur[0.17])) - (dur[0.17] + W_LIN * (dur[1.0] - dur[0.17])))
# memorization distances (as in the original analysis script)
RES = f"{EX}/res_main"; sids = sorted(S); parts_all = sorted({S[s]["participant"] for s in sids})
def nn(A, B, mk, ex=False):
    a = A[:, mk].reshape(len(A), -1); b = B[:, mk].reshape(len(B), -1)
    d2 = (a**2).sum(1)[:, None] + (b**2).sum(1)[None] - 2 * a @ b.T
    if ex: np.fill_diagonal(d2, np.inf)
    return np.sqrt(np.maximum(d2, 0).min(1) / a.shape[1])
mem = []
for f in sorted(glob.glob(f"{RES}/fold_*")):
    fi = int(os.path.basename(f).split("_")[1]); p = os.path.basename(f).split("_", 2)[2]; vp = parts_all[fi % len(parts_all)]
    train = [S[s] for s in sids if S[s]["participant"] not in (p, vp)]
    for s in [s for s in sids if S[s]["participant"] == p]:
        d = S[s]; mk = d["mask"]; gen = np.load(f"{f}/gen_diffusion_{s}.npy").astype(np.float32)
        trM = np.concatenate([t["Ma"] for t in train if t["gait"] == d["gait"]])
        mem.append(dict(participant=p, gen=np.median(nn(gen, trM, mk)), real=np.median(nn(d["Ma"], trM, mk)), within=np.median(nn(d["Ma"], d["Ma"], mk, True))))
MM = pd.DataFrame(mem).groupby("participant").mean()
print("MAE means:", P[["Diffusion (mean of samples)", "Ridge (nested CV)", "Population mean (no own shape)"]].mean().round(3).to_dict())
print("memorization medians gen/real/within:", MM.mean().round(2).to_dict(), "min ratio gen/within %.2f" % (MM.gen / MM.within).min())


# ================= Figure 3 (prediction limit and learning curve) =================

BLUE='#257de0'; AQUA='#00b894'; ORANGE='#f47230'; VIOLET='#6a4ce2'; INK='#191919'; GRAY='#8a8a8a'; LG='#d4d4d4'
GC = {"W": BLUE, "R": AQUA, "S": ORANGE}; GN = {"W": "Walking", "R": "Running", "S": "Skipping"}
def strip(ax, i, v, col, face=None, mk="o", jit=0.10, seed=0, size=22):
    v = np.asarray(v); x = i + np.random.default_rng(seed + i).uniform(-jit, jit, len(v))
    ax.scatter(x, v, s=size, marker=mk, facecolor=face if face else col, edgecolor=col, linewidth=0.9, zorder=3)
    ax.plot([i - 0.24, i + 0.24], [v.mean()] * 2, color=INK, lw=1.6, solid_capstyle="round", zorder=4)



ks = np.array([2, 3, 4, 6, 8, 10]); kk = np.linspace(3, 20, 100)
lin = LCp[LCp.k == 10].linear.mean()

meth = [("Linear interpolation", "Linear\ninterp.", GRAY, "o", "white"), ("Population mean (no own shape)", "Pop.\naverage", GRAY, "s", None),
        ("Linear + mean residual", "Linear +\nresidual", GRAY, "D", None), ("Ridge (nested CV)", "Ridge", INK, "^", None),
        ("Deterministic U-Net", "Determ.\nnetwork", GRAY, "v", None), ("Diffusion (mean of samples)", "Diffusion", VIOLET, "o", None)]


fig_w = 6.78
apply_figure_style(sizes=(10, 9, 8))
fig, ax = plt.subplots(1, 2, figsize=(fig_w, 3.1), gridspec_kw={"width_ratios": [1.3, 1]})
a = ax[0]; a.axhspan(0.042, 0.070, color="#eeeeee", zorder=0)
a.text(-0.45, 0.085, "within-recording noise", fontsize=8, color="#444444", va="bottom")
for i, (k, lab, col, mk, face) in enumerate(meth): strip(a, i, P[k], col, face=face, mk=mk)
a.set_xticks(range(len(meth))); a.set_xticklabels([m[1] for m in meth]); a.set_xlim(-0.55, 5.55)
a.set_ylim(0, 0.62); a.set_ylabel("Error at Mars level (MAE)"); a.grid(True, axis="y"); a.set_axisbelow(True)
a.set_title("All predictors stop at a similar error", loc="left"); goodness_arrow(a, "lower = better", loc="upper right")
b = ax[1]; b.axhspan(0.042, 0.070, color="#eeeeee", zorder=0)
b.plot([2, 20], [lin, lin], color=GRAY, lw=1.0, ls=(0, (4, 2))); b.text(20, lin + 0.012, "linear interp.", fontsize=8, color="#444444", ha="right", va="bottom")
for m, col, lab, mk in [("ridge", INK, "Ridge", "^"), ("lin_res", GRAY, "Linear + residual", "D"), ("pop_avg", "#b5b5b5", "Population avg.", "s")]:
    piv = LCp.pivot(index="participant", columns="k", values=m)[ks]; mean = piv.mean(axis=0).values
    b.plot(ks, mean, color=col, lw=1.4, marker=mk, ms=4.5, zorder=3)
    k5 = np.array([3, 4, 6, 8, 10]); aa, bb = np.linalg.lstsq(np.vstack([np.ones(5), 1 / k5]).T, piv[k5].mean(axis=0).values, rcond=None)[0]
    b.plot(kk, aa + bb / kk, color=col, lw=1.0, ls=(0, (1, 1.5)), zorder=2)
b.text(20, 0.30, "dotted: fitted\na + b/k, extended", fontsize=8, color="#444444", ha="right")
b.legend(handles=[plt.Line2D([], [], color=c, marker=mk, ms=4.5, lw=1.4, label=l) for l, c, mk in
                  [("Ridge", INK, "^"), ("Linear + residual", GRAY, "D"), ("Population average", "#b5b5b5", "s")]], loc="lower left", bbox_to_anchor=(0.0, 0.10), fontsize=8)
b.set_xlim(1.5, 20.5); b.set_ylim(0, 0.62); b.set_xticks([2, 4, 6, 8, 10, 15, 20]); b.set_xlabel("Training participants")
b.set_ylabel("Error at Mars level (MAE)"); b.grid(True, axis="y"); b.set_axisbelow(True); b.set_title("More participants lower it only slightly", loc="left")
plt.tight_layout(w_pad=2.0); panel_letter(a, "A", case="upper"); panel_letter(b, "B", case="upper")
# Methods:
# 1. Experiment 2 leave-one-participant-out predictions of each held-out participant's mean 0.38 g profile (11 participants; Earth–Moon-scaled units).
# 2. Panel A: participant MAE (mean over that participant's sets) for six predictors; bars are means; the band spans the within-recording noise floor (split-half estimates).
# 3. Panel B: conventional predictors refitted on random subsets of the ten non-test participants (15 subsets per size), MAE averaged over subsets and then participants.
# 4. Dotted lines: least-squares fit of a + b/k to 3–10 participants, extended to 20 participants; the dashed line is plain linear interpolation, which needs no training data.
check_and_save(fig, "fig02_limit.png")


# ================= Figure 4 (shared vs individual departures) =================

from matplotlib.patches import Patch
DCI = pd.read_csv(f"{EX}/decomposition_ci.csv").set_index("gait")
SH, IN, NO = "#4d4d4d", "#d9d9d9", INK
rows = ["Walking", "Running", "Skipping", "All gaits"]

apply_figure_style(sizes=(10, 9, 8))
fig, ax = plt.subplots(1, 2, figsize=(6.8, 2.9), gridspec_kw={"width_ratios": [1.2, 1]})
a = ax[0]
for k, g in enumerate(rows[::-1]):
    sh, ind, no = DCI.loc[g, ["shared", "individual", "noise"]] / 100
    shd = max(sh, 0); tot = shd + ind + no; left = 0
    for w, c in [(shd / tot, SH), (ind / tot, IN), (no / tot, NO)]:
        a.barh(k, w, left=left, color=c, height=0.62, edgecolor="white", linewidth=1.0); left += w
    fmt = lambda v: f"{v*100:.0f}%".replace("-", "−")
    if sh > 0.12:
        a.text(shd / tot / 2, k, fmt(sh), ha="center", va="center", fontsize=8, color="white")
        a.text(shd / tot + ind / tot / 2, k, fmt(ind), ha="center", va="center", fontsize=8, color=INK)
    else:
        a.text(shd / tot + 0.02, k, f"shared {fmt(sh)}", ha="left", va="center", fontsize=8, color=INK)
        a.text(0.62, k, f"individual {fmt(ind)}", ha="center", va="center", fontsize=8, color=INK)
a.set_yticks(range(4)); a.set_yticklabels(rows[::-1]); a.set_xlim(0, 1); a.set_xticks([0, 0.5, 1]); a.set_xticklabels(["0", "50", "100"])
a.set_xlabel("Share of error after linear interpolation (%)")
a.legend(handles=[Patch(color=SH, label="Shared"), Patch(color=IN, label="Individual"), Patch(color=NO, label="Noise")], loc="upper center", bbox_to_anchor=(0.45, -0.25), ncol=3, fontsize=8)
a.set_title("Most of the error is individual", loc="left")
b = ax[1]
for i, g in enumerate(["W", "R", "S"]):
    sub = Rset[Rset.gait == g].groupby(["participant", "method"]).MAE.mean().unstack()
    o = sub["Linear interpolation"]; p_ = sub["Population mean (no own shape)"]
    for pp in sub.index: b.plot([i - 0.16, i + 0.16], [o[pp], p_[pp]], color=LG, lw=0.8, zorder=1)
    b.scatter([i - 0.16] * len(o), o, s=22, color=GC[g], zorder=3)
    b.scatter([i + 0.16] * len(p_), p_, s=22, marker="s", facecolor="white", edgecolor=GC[g], linewidth=1.0, zorder=3)
b.set_xticks(range(3)); b.set_xticklabels([GN[g] for g in "WRS"]); b.set_xlim(-0.5, 2.5)
b.set_ylabel("Error at Mars level (MAE)"); b.grid(True, axis="y"); b.set_axisbelow(True)
b.legend(handles=[plt.Line2D([], [], marker="o", ls="", color=INK, label="Own Moon + Earth"),
                  plt.Line2D([], [], marker="s", ls="", markerfacecolor="white", markeredgecolor=INK, label="Others' Mars average")], loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=8)
b.set_title("Own data help except in skipping", loc="left")
plt.tight_layout(w_pad=3.0); panel_letter(a, "A", case="upper", dx=-0.30, dy=1.04); panel_letter(b, "B", case="upper", dx=-0.26, dy=1.08)
# Methods:
# 1. For each Experiment 2 set, the residual between the measured mean 0.38 g profile and the participant's gravity-linear interpolation of their own 0.17 g and 1 g means.
# 2. Panel A: the residual's mean square split into a part shared with other participants of the same gait (their mean residual, leaving the set out), an individual part and split-half stride noise; participant means; a negative shared share (running) is drawn at zero and labelled.
# 3. Panel B: per participant and gait, MAE of the participant's own linear interpolation and of the other participants' mean 0.38 g profile for the same gait; lines join the same participant.
check_and_save(fig, "fig03_individual.png")


# ================= Figure 5 (muscle activation signatures) =================

scen = [("Moon -> Mars", "Moon→\nMars"), ("Earth -> Mars", "Earth→\nMars"), ("Earth -> Moon", "Earth→\nMoon"), ("Earth+Moon -> Mars", "Earth+Moon\n→Mars")]

dg = ["0.21 g", "0.62 g", "0.83 g", ""]

mk = {"Walking": "o", "Running": "s", "Skipping": "D"}; GCn = {"Walking": BLUE, "Running": AQUA, "Skipping": ORANGE}

cg = CG[CG.features == "gain"].set_index("comparison")
sel = [("Walking: Moon -> Mars", "Walk", BLUE), ("Running: Moon -> Mars", "Run", AQUA),
       ("Walking -> Running (Earth)", "Walk→\nrun", GRAY), ("Running -> Walking (Earth)", "Run→\nwalk", GRAY)]


apply_figure_style(sizes=(10, 9, 8))
fig, ax = plt.subplots(1, 2, figsize=(6.8, 3.25), gridspec_kw={"width_ratios": [1.5, 1]})
a = ax[0]
for kk_, g in enumerate(["Walking", "Running", "Skipping"]):
    sub = SIG[(SIG.gait == g) & (SIG.features == "gain")]
    for i, (s, lab) in enumerate(scen):
        v = sub[sub.scenario == s]; main = v[v.classifier == "LinearSVM"].iloc[0]; x = i + (kk_ - 1) * 0.24
        a.plot([x, x], [main.ci_lo, main.ci_hi], color=GCn[g], lw=1.1, zorder=2)
        a.scatter([x], [main.acc], s=30, marker=mk[g], color=GCn[g], zorder=3, label=g if i == 0 else None)
        for acc in v[v.classifier != "LinearSVM"].acc: a.scatter([x + 0.08], [acc], s=6, color=GCn[g], alpha=0.6, zorder=2)
a.plot([-0.5, 3.5], [1 / 11, 1 / 11], color=INK, lw=0.8, ls=(0, (3, 2))); a.text(3.45, 0.13, "chance", fontsize=8, ha="right", va="bottom")
a.set_xticks(range(4)); a.set_xticklabels([f"{l}\n{d}" if d else l for (s, l), d in zip(scen, dg)]); a.set_xlim(-0.5, 3.5); a.set_ylim(0, 1.05)
a.set_yticks([0, 0.5, 1]); a.set_yticklabels(["0", "50", "100"]); a.set_ylabel("Participants identified (%)")
a.grid(True, axis="y"); a.set_axisbelow(True); a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.36), ncol=3, fontsize=8)
a.set_title("Identity persists, except in skipping", loc="left")
b = ax[1]
for i, (k_, lab, c) in enumerate(sel):
    v = cg.loc[k_, ["LinearSVM", "Logistic", "NearestCentroid"]].values.astype(float)
    b.bar(i, v.mean(), color=c, width=0.62, edgecolor="white"); b.scatter([i] * 3, v, s=8, color=INK, zorder=3)
b.plot([-0.5, 3.5], [1 / 7, 1 / 7], color=INK, lw=0.8, ls=(0, (3, 2))); b.text(3.45, 0.17, "chance", fontsize=8, ha="right", va="bottom")
b.set_xticks(range(4)); b.set_xticklabels([s[1] for s in sel]); b.set_xlim(-0.5, 3.5); b.set_ylim(0, 1.05)
b.set_yticks([0, 0.5, 1]); b.set_yticklabels(["0", "50", "100"]); b.grid(True, axis="y"); b.set_axisbelow(True)
b.text(0.5, -0.38, "Moon→Mars", ha="center", fontsize=8, transform=b.get_xaxis_transform())
b.text(2.5, -0.38, "across gait, 1 g", ha="center", fontsize=8, transform=b.get_xaxis_transform())
b.set_title("Across gravity, not across gait", loc="left")
plt.tight_layout(w_pad=2.0); panel_letter(a, "A", case="upper", dx=-0.13, dy=1.09); panel_letter(b, "B", case="upper", dx=-0.20, dy=1.09)
# Methods:
# 1. Experiment 2 strides, one set per participant and gait; envelopes averaged to 64 points per muscle and divided by each recording's channel mean (gain normalization).
# 2. Panel A: classifiers trained on all strides of each participant at the training gravity level(s) and tested on their strides at the test level; accuracy per participant, then averaged (walking and running n = 9, skipping n = 11).
# 3. Large markers: linear support vector machine with participant-bootstrap 95% confidence interval; small dots: logistic regression and nearest-centroid classifiers.
# 4. Panel B: the seven participants who both walked and ran, same electrodes; bars are the mean of the three classifiers (dots); chance is one over the number of participants.
check_and_save(fig, "fig04_signatures.png")


# ================= Figure 6 (timing and activation position) =================

order = ["W", "R", "S"]

apply_figure_style(sizes=(10, 9, 8))
fig, ax = plt.subplots(1, 2, figsize=(6.7, 3.0)); a, b = ax
for i, g in enumerate(order):
    pp = dur[dur.gait == g].groupby("participant")[["dev", "logdev"]].mean()
    v = pp.dev.values; x = i + np.random.default_rng(i).uniform(-0.10, 0.10, len(v))
    a.scatter(x, v, s=22, color=GC[g], zorder=3); a.plot([i - 0.24, i + 0.24], [np.median(v)] * 2, color=INK, lw=1.6, zorder=4)
    a.plot([i - 0.30, i + 0.30], [pp.logdev.median()] * 2, color=GRAY, lw=1.4, ls=(0, (1.5, 1.2)), zorder=2)
    w = PH[PH.gait == g].groupby("participant").w_prof.median().values; x = i + np.random.default_rng(10 + i).uniform(-0.10, 0.10, len(w))
    b.scatter(x, w, s=22, color=GC[g], zorder=3); b.plot([i - 0.24, i + 0.24], [np.median(w)] * 2, color=INK, lw=1.6, zorder=4)
a.axhline(0, color=INK, lw=0.9, ls=(0, (4, 2)), zorder=1)
b.axhline(W_LIN, color=INK, lw=0.9, ls=(0, (4, 2)), zorder=1); b.axhline(W_LOG, color=GRAY, lw=1.2, ls=(0, (1.5, 1.2)), zorder=1)
for x_ in (a, b):
    x_.set_xticks(range(3)); x_.set_xticklabels([GN[g] for g in order]); x_.set_xlim(-0.5, 2.5); x_.grid(True, axis="y"); x_.set_axisbelow(True)
a.set_ylabel("Mars stride duration minus\nlinear prediction (ms)"); a.set_title("Strides shorter than predicted", loc="left")
b.set_ylabel("Mars pattern position\n(0 = Moon-like, 1 = Earth-like)"); b.set_title("More Earth-like only in walking", loc="left")
fig.legend(handles=[plt.Line2D([], [], color=INK, lw=0.9, ls=(0, (4, 2)), label="gravity-linear prediction"),
                    plt.Line2D([], [], color=GRAY, lw=1.4, ls=(0, (1.5, 1.2)), label="log-gravity prediction"),
                    plt.Line2D([], [], color=INK, lw=1.6, label="median")], loc="lower center", bbox_to_anchor=(0.5, -0.02), ncol=3, fontsize=8)
plt.tight_layout(w_pad=2.5, rect=(0, 0.07, 1, 1)); panel_letter(a, "A", case="upper", dx=-0.27, dy=1.06); panel_letter(b, "B", case="upper", dx=-0.27, dy=1.06)
# Methods:
# 1. Experiment 2 sets; stride durations from touchdown to touchdown of the leading foot, averaged per recording, then per participant and gait (walking and running n = 9, skipping n = 11).
# 2. Panel A: 0.38 g mean duration minus the gravity-linear interpolation (weight 0.253) of the 0.17 g and 1 g means; black bars are medians; dotted grey bars mark the median log-gravity prediction (weight 0.454).
# 3. Panel B: per participant and muscle, the least-squares weight placing the 0.38 g mean activation profile between the 0.17 g (0) and 1 g (1) profiles; points are each participant's median over muscles; bars are medians.
check_and_save(fig, "fig05_timing.png")


# ================= Figure 7 (realism and memorization) =================

apply_figure_style(sizes=(10, 9, 8))
fig = plt.figure(figsize=(6.85, 3.4)); gsx = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.4], wspace=0.6, bottom=0.27, top=0.88, left=0.09, right=0.99)
axs = []
for k, (met, lab, ttl) in enumerate([("var_err", "Variability error\n(|SD generated − SD measured|)", "Closer amount,\nmainly in skipping"),
                                     ("r_sd_profile", "Correlation of SD profiles\n(generated vs measured)", "Closer timing,\nmainly in skipping")]):
    ax_ = fig.add_subplot(gsx[0, k]); axs.append(ax_); pv = RZ.pivot(index="set_id", columns="method", values=met)
    for i, g in enumerate(order):
        sub = pv[pv.index.str.split("_").str[2] == g]
        for sid in sub.index: ax_.plot([i - 0.16, i + 0.16], [sub.loc[sid, "Deterministic + own variability"], sub.loc[sid, "Diffusion"]], color=LG, lw=0.7, zorder=1)
        ax_.scatter([i - 0.16] * len(sub), sub["Deterministic + own variability"], s=16, facecolor="white", edgecolor=GRAY, lw=0.9, zorder=3)
        ax_.scatter([i + 0.16] * len(sub), sub["Diffusion"], s=16, color=VIOLET, zorder=3)
    ax_.set_xticks(range(3)); ax_.set_xticklabels(["Walk", "Run", "Skip"]); ax_.set_xlim(-0.5, 2.5)
    ax_.set_ylabel(lab); ax_.grid(True, axis="y"); ax_.set_axisbelow(True); ax_.set_title(ttl, loc="left")
fig.legend(handles=[plt.Line2D([], [], marker="o", ls="", markerfacecolor="white", markeredgecolor=GRAY, label="Deterministic + own variability"),
                    plt.Line2D([], [], marker="o", ls="", color=VIOLET, label="Diffusion model")], loc="lower left", bbox_to_anchor=(0.06, 0.0), ncol=2, fontsize=8)
c = fig.add_subplot(gsx[0, 2]); axs.append(c)
for i, (col, cc, face) in enumerate([("within", GRAY, None), ("gen", VIOLET, None), ("real", INK, "white")]):
    v = MM[col].values; x = i + np.random.default_rng(20 + i).uniform(-0.10, 0.10, len(v))
    c.scatter(x, v, s=20, facecolor=face if face else cc, edgecolor=cc, lw=0.9, zorder=3); c.plot([i - 0.24, i + 0.24], [v.mean()] * 2, color=INK, lw=1.6, zorder=4)
for pp in MM.index: c.plot([1, 2], [MM.loc[pp, "gen"], MM.loc[pp, "real"]], color=LG, lw=0.7, zorder=1)
c.set_xticks(range(3)); c.set_xticklabels(["Within\nrecording", "Generated\n→ training", "Measured\n→ training"]); c.set_xlim(-0.5, 2.5)
c.set_ylabel("Nearest-stride distance (RMS)"); c.set_ylim(0, None); c.grid(True, axis="y"); c.set_axisbelow(True); c.set_title("Generated strides are\nnot training copies", loc="left")
for ax_, L in zip(axs, "ABC"): panel_letter(ax_, L, case="upper", dx=-0.45, dy=1.13)
# Methods:
# 1. Experiment 2 test sets (walking 13, running 9, skipping 11); 128 diffusion samples per set and a comparator made of the deterministic network's prediction plus the participant's own resampled Earth and Moon stride deviations.
# 2. Panel A: mean absolute difference between the pointwise standard-deviation (SD) profiles of generated and measured 0.38 g strides; Panel B: correlation of those SD profiles; lines join the two generators for the same set.
# 3. Panel C: per participant, the median root-mean-square distance from each stride to its nearest neighbour: measured strides to other strides of the same recording, generated strides to the same-gait 0.38 g training strides, and measured test strides to those training strides; bars are means (n = 11).
check_and_save(fig, "fig06_realism.png")


# ================= Figure 2 (method schematic) =================

INK = "#191919"; GRAY = "#8a8a8a"; VIOLET = "#6a4ce2"; FILL = "#f2f2f2"; VFILL = "#ece8fb"


W, H = 7.0, 3.7
def box(x, y, w, h, text, fc=FILL, ec=INK, lw=0.8, fs=8):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.06", fc=fc, ec=ec, lw=lw))
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, linespacing=1.3)
def arr(x0, y0, x1, y1, color=INK, ls="-"):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", lw=0.9, color=color, linestyle=ls, shrinkA=0, shrinkB=0))
def head(x, letter, title):
    ax.text(x, 3.52, letter, fontsize=11, fontweight="bold", va="center"); ax.text(x + 0.22, 3.52, title, fontsize=10, va="center")


apply_figure_style(sizes=(10, 9, 8))
fig = plt.figure(figsize=(6.86, H)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
head(0.05, "A", "Personal reference")
box(0.58, 2.95, 0.95, 0.48, "Moon strides\n0.17 g"); box(1.62, 2.95, 0.95, 0.48, "Earth strides\n1 g")
arr(0.58, 2.70, 0.90, 2.42); arr(1.62, 2.70, 1.30, 2.42)
box(1.10, 2.15, 2.00, 0.48, "Mean profiles " + r"$\bar{X}_M,\ \bar{X}_E$" + "\n(bootstrap means in training)")
arr(1.10, 1.90, 1.10, 1.58)
box(1.10, 1.25, 2.05, 0.60, "Gravity-linear prediction (Eq. 2)\n" + r"$L=\bar{X}_M+0.253\,(\bar{X}_E-\bar{X}_M)$")
ax.text(1.10, 0.62, "Inputs to B and C: " + r"$\bar{X}_M$, $\bar{X}_E$, $L$", fontsize=8, ha="center", color="#444444")
head(2.40, "B", "Training (other participants)")
box(3.62, 3.00, 2.40, 0.40, "Mars strides " + r"$X$")
arr(3.62, 2.79, 3.62, 2.60)
box(3.62, 2.33, 2.40, 0.50, "Residual target (Eq. 3)\n" + r"$y_0=(X-L)\,/\,\sigma_y$")
arr(3.62, 2.07, 3.62, 1.92)
box(3.62, 1.65, 2.40, 0.50, "Noised residual (Eq. 4)\n" + r"$y_t=\sqrt{\bar\alpha_t}\,y_0+\sqrt{1-\bar\alpha_t}\,\epsilon$")
arr(3.62, 1.39, 3.62, 1.24)
box(3.62, 0.88, 2.40, 0.68, r"1-D U-Net $\epsilon_\theta$" + "\ninputs: " + r"$y_t$, $\bar{X}_E$, $\bar{X}_M$, mask" + "\nconditions: step " + r"$t$" + ", gait, speed", fc=VFILL, ec=VIOLET, lw=1.3)
arr(3.62, 0.53, 3.62, 0.40)
box(3.62, 0.22, 2.40, 0.32, "Masked noise-prediction loss (Eq. 5)")
head(5.05, "C", "Generation")
box(6.00, 3.00, 1.80, 0.48, "Noise\n" + r"$y_T\sim\mathcal{N}(0,I)$")
arr(6.00, 2.75, 6.00, 2.53)
box(6.00, 2.22, 1.80, 0.56, "1,000 reverse steps\n" + r"with trained $\epsilon_\theta$ (Eq. 6)", fc=VFILL, ec=VIOLET, lw=1.3)
arr(6.00, 1.93, 6.00, 1.74)
box(6.00, 1.50, 1.80, 0.40, r"Residual $\hat{y}_0$")
arr(6.00, 1.29, 6.00, 1.08)
box(6.00, 0.70, 1.80, 0.70, "Held-out person's\nMars strides\n" + r"$\hat{X}=L+\sigma_y\,\hat{y}_0$", fc="white", ec=INK, lw=1.5)
ax.text(6.00, 0.17, "128 strides per set", fontsize=8, ha="center", color="#444444")
arr(4.86, 0.88, 5.08, 2.10, color=GRAY, ls=(0, (3, 2)))
# Methods:
# 1. Schematic of the Experiment 2 personalized residual diffusion model as implemented: inputs, target, noising, network, loss and generation.
# 2. Symbols follow the numbered equations of the manuscript (Eqs. 2-6); sizes are those of the trained model (48 x 256 input, 1,000 diffusion steps, 128 generated strides per set).
save(fig, "fig02_method.png")


# ================= Figure 8 (calibration at the target gravity) =================
Dc = pd.read_csv(f"{EX}/calibration_by_set.csv")
NSc = [0, 1, 2, 3, 5, 10, 15]; xs = np.arange(len(NSc))
def calib_curve(by):
    sub = Dc[(Dc.method == "Ridge + own strides") | (Dc.method == "Ridge")]
    return sub.groupby([by, "n"]).MAE.mean().unstack()[NSc]
RP = calib_curve("participant"); Gc = calib_curve("gait")
OP = Dc[Dc.method == "Own strides only"].groupby(["participant", "n"]).MAE.mean().unstack()[NSc[1:]]
floor_p = Dc[Dc.method == "Own strides, whole first half"].groupby("participant").MAE.mean()
floor_g = Dc[Dc.method == "Own strides, whole first half"].groupby("gait").MAE.mean()
lin0 = Dc[Dc.method == "Linear interpolation"].groupby("participant").MAE.mean().mean()
apply_figure_style(sizes=(10, 9, 8))
fig, (a, b) = plt.subplots(1, 2, figsize=(6.9, 3.2), gridspec_kw={"width_ratios": [1.15, 1]})
a.axhspan(floor_p.min(), floor_p.max(), color="#eeeeee", zorder=0)
a.text(-0.2, 0.015, "band: whole first half", fontsize=8, color="#444444", ha="left", va="bottom")
for p in RP.index: a.plot(xs, RP.loc[p].values, color=LG, lw=0.7, zorder=1)
a.plot(xs, RP.mean().values, color=INK, lw=1.6, marker="o", ms=4.5, zorder=3, label="Ridge + own strides")
a.plot(xs[1:], OP.mean().values, color=GRAY, lw=1.2, marker="o", ms=4.5, mfc="white", zorder=3, label="Own strides only")
a.scatter([0], [lin0], marker="D", s=22, facecolor="white", edgecolor=GRAY, zorder=3, label="Linear interp.")
for ax_ in (a, b):
    ax_.set_xticks(xs); ax_.set_xticklabels([str(n) for n in NSc]); ax_.set_xlim(-0.3, 6.3); ax_.set_ylim(0, 0.62)
    ax_.set_xlabel("Own strides at Mars level"); ax_.set_ylabel("Error at Mars level (MAE)"); ax_.grid(True, axis="y"); ax_.set_axisbelow(True)
a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=3, fontsize=8, columnspacing=1.0, handlelength=1.6)
a.set_title("A few strides remove most of the error", loc="left")
for g in ["W", "R", "S"]:
    b.plot(xs, Gc.loc[g].values, color=GC[g], lw=1.4, marker="o", ms=4, label=GN[g], zorder=3)
    b.plot([5.6, 6.3], [floor_g[g]] * 2, color=GC[g], lw=1.2, ls=(0, (2, 1.5)), zorder=2)
b.text(6.3, 0.015, "dashed: whole first half", fontsize=8, color="#444444", ha="right", va="bottom")
b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=3, fontsize=8, columnspacing=1.0, handlelength=1.6)
b.set_title("Largest gain in skipping", loc="left")
plt.tight_layout(w_pad=2.0); panel_letter(a, "A", case="upper"); panel_letter(b, "B", case="upper")
save(fig, "fig08_calibration.png")
