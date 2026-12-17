"""Shared, individual and noise shares of the departure from gravity-linear behaviour (Eq. 12),
with participant-bootstrap 95% confidence intervals. Reads decomposition_by_set.csv (from exp2_robust.py)."""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import EXP2
D = pd.read_csv(f"{EXP2}/decomposition_by_set.csv")   # mean squares per set: total, shared, individual, noise
def shares(sub):
    """Per participant: each component summed over that participant's sets, as % of the summed total."""
    Q = sub.groupby("participant")[["total", "shared", "individual", "noise"]].sum()
    return pd.DataFrame({c: 100 * Q[c] / Q.total for c in ["shared", "individual", "noise"]})
rng = np.random.default_rng(7); rows = []
for name, sub in [("Walking", D[D.gait == "W"]), ("Skipping", D[D.gait == "S"]), ("Running", D[D.gait == "R"]), ("All gaits", D)]:
    S = shares(sub); v = S.values; n = len(v)
    B = np.array([v[rng.integers(0, n, n)].mean(0) for _ in range(10000)])
    lo, hi = np.percentile(B, [2.5, 97.5], axis=0)
    rows.append(dict(gait=name, n=n, **dict(zip(S.columns, v.mean(0))), **{f"{c}_lo": x for c, x in zip(S.columns, lo)},
                     **{f"{c}_hi": x for c, x in zip(S.columns, hi)}))
T = pd.DataFrame(rows); T.to_csv(f"{EXP2}/decomposition_ci.csv", index=False); print(T.round(1).to_string(index=False))
