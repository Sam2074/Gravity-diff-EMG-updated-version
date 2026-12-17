"""Learning-curve summary (Eq. 13): fit MAE(k) = a + b/k to k = 3-10 training participants, with a
participant-bootstrap 95% CI for the asymptote a. Reads learning_curve_by_participant.csv (from exp2_learning_curve.py)."""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import EXP2
P = pd.read_csv(f"{EXP2}/learning_curve_by_participant.csv")
k5 = np.array([3, 4, 6, 8, 10]); A = np.vstack([np.ones(len(k5)), 1 / k5]).T
fit = lambda pv: np.linalg.lstsq(A, pv.mean(0), rcond=None)[0]
rng = np.random.default_rng(1); rows = []
for m in ["ridge", "lin_res", "pop_avg"]:
    full = P.pivot(index="participant", columns="k", values=m); pv = full[k5].values; n = len(pv)
    a, b = fit(pv); boot = [fit(pv[rng.integers(0, n, n)])[0] for _ in range(5000)]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    rows.append(dict(method=m, k6=full[6].mean(), k8=full[8].mean(), k10=full[10].mean(), change_8to10=full[10].mean() - full[8].mean(),
                     improved_8to10=int((full[10] < full[8]).sum()), asymptote=a, asym_lo=lo, asym_hi=hi,
                     gain_10_to_inf=full[10].mean() - a, max_fit_resid=np.abs(A @ [a, b] - pv.mean(0)).max()))
T = pd.DataFrame(rows); T.to_csv(f"{EXP2}/learning_curve_summary.csv", index=False); print(T.round(4).to_string(index=False))
