import os
"""Learning curve: Mars-level prediction error vs number of training participants.
For each held-out participant (11 folds), random subsets of k of the 10 non-test participants
are used to fit (i) ridge regression (nested leave-one-participant-out CV over the original grid),
(ii) linear interpolation + mean residual, (iii) population average. Plain linear interpolation
needs no training data and is shown as a constant reference."""
import sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from paths import EXP2, RAW
from exp2_common import *
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge

X, M, ch = load(); S = build_sets(X, M, ch)
sids = sorted(S); parts = sorted({S[s]["participant"] for s in sids})
G = {"W": 0, "S": 1, "R": 2}
GRID = [(a, n) for a in [10, 100, 1e3, 1e4] for n in [3, 5, 10]]   # as in the paper
KS = [2, 3, 4, 6, 8, 10]; NSUB = 15; rng = np.random.default_rng(2026)

def mae(pred, d): return float(np.mean(np.abs(pred - d["_Ma"])[d["mask"]]))
def lin(d): return d["Mo"].mean(0) + W_LIN * (d["E"].mean(0) - d["Mo"].mean(0))
FE = {}
for sid in sids:
    d = S[sid]; mk = d["mask"][:, None]; E = np.where(mk, d["E"].mean(0), 0); Mo = np.where(mk, d["Mo"].mean(0), 0)
    L = Mo + W_LIN * (E - Mo); oh = np.zeros(3); oh[G[d["gait"]]] = 1
    d["_f"] = np.concatenate([(E - Mo).ravel(), L.ravel()]); d["_oh"] = oh; d["_L"] = L
    d["_y"] = np.where(mk, d["Ma"].mean(0) - L, 0).ravel(); d["_Ma"] = d["Ma"].mean(0)
def ridge_fit_all(tr):
    """Fit PCA once (exact SVD) and closed-form ridge (with intercept) for every grid point."""
    F = np.array([d["_f"] for d in tr]); O = np.array([d["_oh"] for d in tr]); Y = np.array([d["_y"] for d in tr])
    mu = F.mean(0); U, s, Vt = np.linalg.svd(F - mu, full_matrices=False)
    models = {}
    for n in {3, 5, 10}:
        k = max(1, min(n, len(F) - 1)); comps = Vt[:k]
        Z = np.hstack([(F - mu) @ comps.T, 10 * O]); zm = Z.mean(0); ym = Y.mean(0)
        Uz, sz, Vzt = np.linalg.svd(Z - zm, full_matrices=False); UtY = Uz.T @ (Y - ym)
        for a in [10, 100, 1e3, 1e4]:
            coef = Vzt.T @ ((sz / (sz**2 + a))[:, None] * UtY)
            models[(a, n)] = (mu, comps, zm, ym, coef)
    return models
def ridge_pred(model, te):
    mu, comps, zm, ym, coef = model
    return [d["_L"] + (ym + (np.hstack([(d["_f"] - mu) @ comps.T, 10 * d["_oh"]]) - zm) @ coef).reshape(12, 256) for d in te]
def ridge_nested(tr_sets, te_sets):
    inner = sorted({d["participant"] for d in tr_sets})
    if len(inner) < 3:
        return ridge_pred(ridge_fit_all(tr_sets)[(1e3, 5)], te_sets)
    errs = {g: [] for g in GRID}
    for q in inner:
        tr = [d for d in tr_sets if d["participant"] != q]; te = [d for d in tr_sets if d["participant"] == q]
        if not {d["gait"] for d in te} <= {d["gait"] for d in tr}: continue
        ms = ridge_fit_all(tr)
        for g in GRID: errs[g] += [mae(p, d) for d, p in zip(te, ridge_pred(ms[g], te))]
    best = min(GRID, key=lambda g: np.mean(errs[g]) if errs[g] else np.inf)
    return ridge_pred(ridge_fit_all(tr_sets)[best], te_sets)
def mean_by_gait(tr_sets, fn):
    out = {}
    for g in "WSR":
        acc = np.zeros((12, 256)); cnt = np.zeros(12)
        for d in tr_sets:
            if d["gait"] == g: m = d["mask"]; acc[m] += fn(d)[m]; cnt[m] += 1
        out[g] = acc / np.maximum(cnt, 1)[:, None]
    return out

rows = []
for p in parts:
    test = [S[s] for s in sids if S[s]["participant"] == p]
    others = sorted({S[s]["participant"] for s in sids} - {p}); need = {d["gait"] for d in test}
    for k in KS:
        subs = []; tries = 0
        while len(subs) < (1 if k == len(others) else NSUB) and tries < 2000:
            tries += 1; sub = tuple(sorted(rng.choice(others, k, replace=False)))
            tr = [S[s] for s in sids if S[s]["participant"] in sub]
            if need <= {d["gait"] for d in tr} and sub not in subs: subs.append(sub)
        for j, sub in enumerate(subs):
            tr = [S[s] for s in sids if S[s]["participant"] in sub]
            res = mean_by_gait(tr, lambda d: d["Ma"].mean(0) - lin(d)); pop = mean_by_gait(tr, lambda d: d["Ma"].mean(0))
            rp = ridge_nested(tr, test)
            for d, r in zip(test, rp):
                rows.append(dict(participant=p, k=k, sub=j, gait=d["gait"],
                                 ridge=mae(r, d), lin_res=mae(lin(d) + res[d["gait"]], d),
                                 pop_avg=mae(pop[d["gait"]], d), linear=mae(lin(d), d)))
    print(p, "done", flush=True)
R = pd.DataFrame(rows); R.to_csv(f"{EXP2}/learning_curve_by_set.csv", index=False)
# participant MAE = mean over sets; then mean over subsets; then over participants
P = R.groupby(["participant", "k", "sub"])[["ridge", "lin_res", "pop_avg", "linear"]].mean().groupby(["participant", "k"]).mean()
summ = P.groupby("k").agg(["mean"]).droplevel(1, axis=1)
print(summ.round(4))
P.reset_index().to_csv(f"{EXP2}/learning_curve_by_participant.csv", index=False)
