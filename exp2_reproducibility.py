"""Recording check, across-speed reproducibility (Supplementary Table S12), identity of generated strides (Table 6),
electrode-placement positive control, Figure 1C permutation test, sex and deterministic-network checks."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import EXP2, RAW

# ---- recordings: every condition recorded once ----

import sys, re, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rparse import read_rdata
obj, _ = read_rdata(RAW)
Draw = obj[0][1]; rnames = Draw.names()
rows = []
for nm in rnames:
    m = re.match(r"MOLO_(L_\d+)_(\w+?)_([WSR])_([\d.]+)ms_([\d.]+)g_(\w+)$", nm)
    rows.append(dict(rec=nm, part=m.group(1), code1=m.group(2), gait=m.group(3), speed=float(m.group(4)), g=float(m.group(5)), typ=m.group(6)) if m else dict(rec=nm))
RR = pd.DataFrame(rows)
print(len(RR), "recordings;", RR.typ.value_counts().to_dict())
dup = RR.groupby(["part", "gait", "speed", "g"]).rec.count()
print("conditions recorded more than once:", int((dup > 1).sum()))
print(RR[RR.set_index(["part","gait","speed","g"]).index.isin(dup[dup > 1].index)].sort_values(["part","gait","speed","g"])[["part","gait","speed","g","typ","code1"]].to_string())


# ---- reproducibility across speeds, identity of generated strides, electrode-placement control ----

import sys, glob, os, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exp2_common import load, build_sets, W_LIN
from sklearn.svm import LinearSVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
X, M, ch = load(); S = build_sets(X, M, ch); sids = sorted(S)
EX = EXP2; rng = np.random.default_rng(2026)
def L_of(d): return d["Mo"].mean(0) + W_LIN * (d["E"].mean(0) - d["Mo"].mean(0))
def resid(d): return d["Ma"].mean(0) - L_of(d)

# ---------- A. Is the individual gravity response reproducible across independent recordings? ----------
# walkers recorded at two speeds: each speed has its own three recordings (Moon, Mars, Earth)
W = {s: S[s] for s in sids if S[s]["gait"] == "W"}
by_p = {}
for s, d in W.items(): by_p.setdefault(d["participant"], []).append(s)
two = {p: sorted(v) for p, v in by_p.items() if len(v) == 2}
print("walkers with two speeds:", list(two))
def rcorr(a, b, mk): return np.corrcoef(a[mk].ravel(), b[mk].ravel())[0, 1]
same, diff = [], []
for p, (sa, sb) in two.items():
    mk = S[sa]["mask"] & S[sb]["mask"]; same.append(rcorr(resid(S[sa]), resid(S[sb]), mk))
allW = sorted(W)
for i, a in enumerate(allW):
    for b in allW[i + 1:]:
        if W[a]["participant"] != W[b]["participant"] and W[a]["speed"] != W[b]["speed"]:
            mk = W[a]["mask"] & W[b]["mask"]; diff.append(rcorr(resid(W[a]), resid(W[b]), mk))
print("residual correlation across speeds: same person", np.round(same, 2), "| different people median %.2f (range %.2f to %.2f, n=%d)" % (np.median(diff), min(diff), max(diff), len(diff)))
print("same-person correlations above every different-person correlation:", sum(x > max(diff) for x in same), "of", len(same))
# prediction of a held-out speed's Mars profile from the same person's other-speed residual
rows = []
for p, (sa, sb) in two.items():
    for src, tgt in [(sa, sb), (sb, sa)]:
        d = S[tgt]; mk = d["mask"]
        others = [W[s] for s in allW if W[s]["participant"] != p]
        mres = np.mean([resid(o) for o in others], axis=0)
        mae = lambda pr: float(np.mean(np.abs(pr - d["Ma"].mean(0))[mk]))
        rows.append(dict(participant=p, target=tgt, linear=mae(L_of(d)), linear_plus_others=mae(L_of(d) + mres),
                         linear_plus_own_other_speed=mae(L_of(d) + resid(S[src]))))
TR = pd.DataFrame(rows); print(TR.round(3).to_string(index=False)); print(TR.mean(numeric_only=True).round(3).to_dict())
TR.to_csv(f"{EX}/retest_across_speed.csv", index=False)

# ---------- shared feature function (as in the identification analysis) ----------
def feats(A, mask):
    A = A / np.maximum(A.mean(axis=(0, 2), keepdims=True), 1e-9); A = A.reshape(len(A), 12, 64, 4).mean(3); A[:, ~mask] = 0
    return A.reshape(len(A), -1)
clf = lambda: make_pipeline(StandardScaler(), LinearSVC(C=0.01, max_iter=20000))
pick = {}
for s, d in S.items():
    k = (d["gait"], d["participant"])
    if k not in pick or len(d["Ma"]) > len(S[pick[k]]["Ma"]): pick[k] = s

# ---------- B. Do generated strides carry the person's identity? ----------
def gen_file(root, s, tag):
    f = glob.glob(f"{root}/fold_*_{S[s]['participant']}/{tag}_{s}.npy"); return f[0] if f else None
idrows = []
for g in "WRS":
    parts = sorted(p for (gg, p) in pick if gg == g)
    Xtr = np.concatenate([feats(S[pick[(g, p)]][k], S[pick[(g, p)]]["mask"]) for p in parts for k in ("E", "Mo")])
    ytr = np.concatenate([[i] * (len(S[pick[(g, p)]]["E"]) + len(S[pick[(g, p)]]["Mo"])) for i, p in enumerate(parts)])
    m = clf().fit(Xtr, ytr)
    for i, p in enumerate(parts):
        s = pick[(g, p)]; d = S[s]
        r = dict(gait=g, participant=p, measured=(m.predict(feats(d["Ma"], d["mask"])) == i).mean())
        for lab, root, tag in [("generated_with_own", f"{EX}/res_main", "gen_diffusion"), ("generated_without_own", f"{EX}/res_abl", "gen_diffusion_noown")]:
            f = gen_file(root, s, tag)
            r[lab] = (m.predict(feats(np.load(f).astype(np.float64), d["mask"])) == i).mean() if f else np.nan
        idrows.append(r)
ID = pd.DataFrame(idrows); ID.to_csv(f"{EX}/identity_generated.csv", index=False)
print(ID.groupby("gait")[["measured", "generated_with_own", "generated_without_own"]].mean().round(3))
print("missing generated files:", int(ID.isna().sum().sum()))

# ---------- C. Positive control: can the cross-gait test detect electrode placement at all? ----------
# relative channel gains (per-stride channel means of the raw envelope, log, centred across channels) depend strongly on placement
Mm = M.reset_index(drop=True)
def gain_feats(rec):
    A = X[Mm.index[Mm.recording == rec]]; v = np.log(np.maximum(A.mean(axis=2), 1e-9)); return v - v.mean(1, keepdims=True)
both = sorted(set(p for (g, p) in pick if g == "W") & set(p for (g, p) in pick if g == "R"))
def rec_of(p, g, grav): s = pick[(g, p)]; return Mm[(Mm.set_id == s) & (Mm.gravity == grav)].recording.iloc[0]
ctrl = {}
for name, (g1, g2, gr1, gr2) in {"amplitude: walking -> running (1 g)": ("W", "R", 1.0, 1.0), "amplitude: running -> walking (1 g)": ("R", "W", 1.0, 1.0),
                                 "amplitude: walking Moon -> Mars": ("W", "W", 0.17, 0.38), "amplitude: running Moon -> Mars": ("R", "R", 0.17, 0.38)}.items():
    Xa = np.concatenate([gain_feats(rec_of(p, g1, gr1)) for p in both]); ya = np.concatenate([[i] * len(gain_feats(rec_of(p, g1, gr1))) for i, p in enumerate(both)])
    m = make_pipeline(StandardScaler(), LinearSVC(C=0.01, max_iter=20000)).fit(Xa, ya)
    ctrl[name] = np.mean([(m.predict(gain_feats(rec_of(p, g2, gr2))) == i).mean() for i, p in enumerate(both)])
print({k: round(v, 3) for k, v in ctrl.items()}, "chance", round(1 / len(both), 3))
pd.Series(ctrl).to_csv(f"{EX}/placement_positive_control.csv")


# ---- permutation tests and bootstrap intervals ----

import itertools
# --- across-speed retest: exact permutation over pairings of the four two-speed walkers ---
ps = list(two); A_ = [two[p][0] for p in ps]; B_ = [two[p][1] for p in ps]
Cm = np.array([[rcorr(resid(S[a]), resid(S[b]), S[a]["mask"] & S[b]["mask"]) for b in B_] for a in A_])
obs = np.mean(np.diag(Cm)); perms = [np.mean([Cm[i, j] for i, j in enumerate(pm)]) for pm in itertools.permutations(range(4))]
p_retest = np.mean([x >= obs - 1e-12 for x in perms])
print("retest: mean same-person r %.2f vs mean of all pairings %.2f; exact permutation p = %.3f (24 pairings)" % (obs, np.mean(Cm), p_retest))

# --- Figure 1C: permutation test of 'own Moon pattern closest' ---
def gnorm_mean(A, mask):
    m = A.mean(0); m = m / np.maximum(m.mean(1, keepdims=True), 1e-9); m = m.reshape(12, 64, 4).mean(2); m[~mask] = np.nan; return m
def corr(a, b):
    ok = ~np.isnan(a) & ~np.isnan(b); return np.corrcoef(a[ok], b[ok])[0, 1]
fig1 = {}
for g in "WRS":
    parts = sorted(p for (gg, p) in pick if gg == g)
    Mo = [gnorm_mean(S[pick[(g, p)]]["Mo"], S[pick[(g, p)]]["mask"]).ravel() for p in parts]
    Ma = [gnorm_mean(S[pick[(g, p)]]["Ma"], S[pick[(g, p)]]["mask"]).ravel() for p in parts]
    C = np.array([[corr(Ma[r], Mo[c]) for c in range(len(parts))] for r in range(len(parts))])
    own = int(sum(np.argmax(C[i]) == i for i in range(len(parts))))
    null = [sum(np.argmax(C[i, pm]) == i for i in range(len(parts))) for pm in (rng.permutation(len(parts)) for _ in range(10000))]
    fig1[g] = dict(n=len(parts), own_best=own, p=(1 + sum(x >= own for x in null)) / 10001)
print("Figure 1C:", fig1)

# --- identity of generated strides: participant-bootstrap CIs ---
def boot(v): v = np.asarray(v); b = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(10000)]; return np.percentile(b, [2.5, 97.5])
for g in "WRS":
    sub = ID[ID.gait == g]
    print(g, {c: "%.0f%% [%.0f, %.0f]" % (100 * sub[c].mean(), *(100 * boot(sub[c]))) for c in ["measured", "generated_with_own", "generated_without_own"]},
          "| generated-with-own correct for", int((sub.generated_with_own > 0.5).sum()), "of", len(sub))
pd.DataFrame(fig1).T.to_csv(f"{EX}/fig1c_permutation.csv"); pd.DataFrame(Cm, index=A_, columns=B_).to_csv(f"{EX}/retest_matrix.csv")


# ---- sex and deterministic-network checks ----

from scipy import stats
P = pd.read_csv(f"{EX}/exp2_all_results_by_participant.csv").pivot(index="participant", columns="method", values="MAE")

import json
det = []
for f in sorted(glob.glob(f"{EX}/res_main/fold_*/fold_info.json")):
    j = json.load(open(f)); k = [k for k in j if "determ" in k.lower()]
    det.append((j["test"], j[k[0]].get("best_epoch") if k else None))
print("deterministic best epochs:", det)
sex = M.groupby("participant").sex.first()
lin = P["Linear interpolation"]; rid = P["Ridge (nested CV)"]
for name, v in [("linear interpolation MAE", lin), ("ridge MAE", rid)]:
    f_, m_ = v[sex[v.index] == "F"], v[sex[v.index] == "M"]
    print(name, "F %.3f (n=%d) vs M %.3f (n=%d); Mann-Whitney p = %.2f" % (f_.mean(), len(f_), m_.mean(), len(m_), stats.mannwhitneyu(f_, m_).pvalue))


# ---- Supplementary Table S12 ----

TR = pd.read_csv(f"{EX}/retest_across_speed.csv"); Cm_ = pd.read_csv(f"{EX}/retest_matrix.csv", index_col=0)
lines = ["**Supplementary Table S12.** Reproducibility of individual departures from gravity-linear behaviour across independent recordings (four walkers recorded at 1.11 and 1.39 m/s, each speed with its own Moon, Mars and Earth recordings).", "",
         "| Participant | Residual correlation between speeds | Target speed (m/s) | MAE, linear interpolation | MAE, + others' mean residual | MAE, + own residual from other speed |",
         "|------------|-------------|--------|-----------|-----------|-----------|"]
for p in two:
    r_ = Cm_.loc[two[p][0], two[p][1]]
    for _, row in TR[TR.participant == p].iterrows():
        lines.append(f"| {p} | {r_:.2f} | {row.target.split('_')[-1]} | {row.linear:.3f} | {row.linear_plus_others:.3f} | {row.linear_plus_own_other_speed:.3f} |")
lines.append(f"| **Mean** | **{np.mean(np.diag(Cm_.values)):.2f}** | | **{TR.linear.mean():.3f}** | **{TR.linear_plus_others.mean():.3f}** | **{TR.linear_plus_own_other_speed.mean():.3f}** |")
lines += ["", f"*Residual = measured Mars mean profile minus gravity-linear interpolation, Earth–Moon-scaled units. Correlations between different people at different speeds: median {np.median(diff):.2f} (range {min(diff):.2f} to {max(diff):.2f}; n = {len(diff)} pairs). Exact permutation test over the 24 pairings of the four walkers: p = {p_retest:.3f}.*"]
open(f"{EX}/supp_table_S12.md", "w").write("\n".join(lines)); print("\n".join(lines))

