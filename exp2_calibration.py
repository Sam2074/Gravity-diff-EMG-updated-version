"""Calibration at the target gravity (Eq. 15; Figure 8; Supplementary Table S13).

Each test set's Mars-level strides are split in time: the mean of the second half is the target and the first n
strides (n = 1, 2, 3, 5, 10, 15) are calibration data. The calibrated prediction is P + n/(n + kappa) (C_n - P), with
P the ridge prediction (fold hyperparameters from the training run) and kappa chosen by leave-one-participant-out
cross-validation within the ten non-test participants. Needs res_main/ from the training run."""
import os, sys, glob, json
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import EXP2
from exp2_common import load, build_sets, W_LIN

X, M, ch = load(); S = build_sets(X, M, ch); sids = sorted(S)
parts = sorted({S[s]["participant"] for s in sids}); GAITS = {"W": 0, "S": 1, "R": 2}
NS = [1, 2, 3, 5, 10, 15]; KAPPAS = [0, 0.5, 1, 2, 3, 5, 8, 13, 20, 35, 50, 100]

def ridge_features(d):
    E, Mo = d["E"].mean(0), d["Mo"].mean(0); mk = d["mask"][:, None]
    E, Mo = np.where(mk, E, 0), np.where(mk, Mo, 0)
    lin = Mo + W_LIN * (E - Mo); oh = np.zeros(3); oh[GAITS[d["gait"]]] = 1
    return np.concatenate([(E - Mo).ravel(), lin.ravel()]), oh, lin

def ridge_fit_predict(train_sets, test_sets, alpha, ncomp):
    F, O, Y = [], [], []
    for d in train_sets:
        f, oh, lin = ridge_features(d); F.append(f); O.append(oh)
        Y.append(np.where(d["mask"][:, None], d["Ma"].mean(0) - lin, 0).ravel())
    F, O, Y = np.array(F), np.array(O), np.array(Y)
    pca = PCA(min(ncomp, len(F) - 1)).fit(F); mdl = Ridge(alpha=alpha).fit(np.hstack([pca.transform(F), 10 * O]), Y)
    return [ridge_features(d)[2] + mdl.predict(np.hstack([pca.transform(ridge_features(d)[0][None]), 10 * ridge_features(d)[1][None]])).reshape(12, 256)
            for d in test_sets]

mae = lambda pred, obs, mk: float(np.mean(np.abs(pred - obs)[mk]))
def split(d): A = d["Ma"]; h = len(A) // 2; return A[:h], A[h:].mean(0)
def lin_of(d): return d["Mo"].mean(0) + W_LIN * (d["E"].mean(0) - d["Mo"].mean(0))
hp = {}
for f in glob.glob(f"{EXP2}/res_main/fold_*/fold_info.json"):
    j = json.load(open(f)); hp[j["test"]] = tuple(j["ridge_hp"])

rows = []
for p in parts:
    test = [s for s in sids if S[s]["participant"] == p]; nontest = [s for s in sids if S[s]["participant"] != p]
    inner = {k: [] for k in KAPPAS}
    for q in sorted({S[s]["participant"] for s in nontest}):
        tr = [S[s] for s in nontest if S[s]["participant"] != q]; te = [s for s in nontest if S[s]["participant"] == q]
        for s, pr in zip(te, ridge_fit_predict(tr, [S[s] for s in te], *hp[p])):
            cal, T = split(S[s]); mk = S[s]["mask"]
            for n in NS:
                C = cal[:n].mean(0)
                for k in KAPPAS: inner[k].append(mae(pr + n / (n + k) * (C - pr), T, mk))
    kbest = min(KAPPAS, key=lambda k: np.mean(inner[k]))
    for s, pr in zip(test, ridge_fit_predict([S[s] for s in nontest], [S[s] for s in test], *hp[p])):
        d = S[s]; cal, T = split(d); mk = d["mask"]; h = len(cal)
        dur = float(M[(M.set_id == s) & np.isclose(M.gravity, 0.38)].duration_s.mean())
        base = dict(participant=p, set_id=s, gait=d["gait"], n_first_half=h, mars_stride_s=dur, kappa=kbest)
        rows.append(dict(base, n=0, method="Linear interpolation", MAE=mae(lin_of(d), T, mk)))
        rows.append(dict(base, n=0, method="Ridge", MAE=mae(pr, T, mk)))
        rows.append(dict(base, n=h, method="Own strides, whole first half", MAE=mae(cal.mean(0), T, mk)))
        rng = np.random.default_rng(2026)
        for n in NS:
            C = cal[:n].mean(0)
            rows.append(dict(base, n=n, method="Own strides only", MAE=mae(C, T, mk)))
            rows.append(dict(base, n=n, method="Ridge + own strides", MAE=mae(pr + n / (n + kbest) * (C - pr), T, mk)))
            draws = [rng.choice(h, n, replace=False) for _ in range(200)]
            rows.append(dict(base, n=n, method="Own strides only (random)", MAE=np.mean([mae(cal[i].mean(0), T, mk) for i in draws])))
            rows.append(dict(base, n=n, method="Ridge + own strides (random)", MAE=np.mean([mae(pr + n / (n + kbest) * (cal[i].mean(0) - pr), T, mk) for i in draws])))
D = pd.DataFrame(rows); D.to_csv(f"{EXP2}/calibration_by_set.csv", index=False)

Pm = D.groupby(["method", "n", "participant"]).MAE.mean()
ridge_p = D[D.method == "Ridge"].groupby("participant").MAE.mean()
floor_p = D[D.method == "Own strides, whole first half"].groupby("participant").MAE.mean()
rng = np.random.default_rng(7); out = []
for m in ["Own strides only", "Ridge + own strides", "Own strides only (random)", "Ridge + own strides (random)"]:
    for n in NS:
        v = Pm.loc[(m, n)].reindex(ridge_p.index); dlt = (v - ridge_p).values
        boot = [dlt[rng.integers(0, len(dlt), len(dlt))].mean() for _ in range(10000)]
        out.append(dict(method=m, n=n, MAE=v.mean(), diff_vs_ridge=dlt.mean(), ci_lo=np.percentile(boot, 2.5), ci_hi=np.percentile(boot, 97.5),
                        better_than_ridge=int((dlt < 0).sum()), p=wilcoxon(v, ridge_p, method="exact").pvalue,
                        gap_closed=((ridge_p - v) / (ridge_p - floor_p)).mean()))
O = pd.DataFrame(out); O.to_csv(f"{EXP2}/calibration_summary.csv", index=False)
print("ridge %.3f | whole first half %.3f" % (ridge_p.mean(), floor_p.mean())); print(O.round(3).to_string(index=False))
