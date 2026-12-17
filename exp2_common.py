"""Shared data handling and metrics for Experiment 2 (personalized Mars prediction)."""
from paths import EXP2
import numpy as np, pandas as pd, json
W_LIN = (0.38-0.17)/(1.00-0.17)

def load(base=f"{EXP2}"):
    X=np.load(f"{base}/exp2_X_raw.npy"); M=pd.read_csv(f"{base}/exp2_metadata.csv")
    ch=json.load(open(f"{base}/exp2_channels.json"))
    return X,M,ch

def build_sets(X,M,ch):
    sets={}
    for sid,grp in M.groupby("set_id",sort=True):
        d={"participant":grp.participant.iloc[0],"gait":grp.gait.iloc[0],"speed":float(grp.speed.iloc[0]),"sex":grp.sex.iloc[0]}
        mask=np.ones(len(ch),bool)
        for rc in grp.rail_channels.dropna():
            for c in str(rc).split(";"):
                if c: mask[ch.index(c)]=False
        d["mask"]=mask
        raw={}
        for g,key in [(1.0,"E"),(0.17,"Mo"),(0.38,"Ma")]:
            raw[key]=X[grp.index[np.isclose(grp.gravity.values,g)]]
        scale=0.5*(raw["E"].mean(axis=(0,2))+raw["Mo"].mean(axis=(0,2)))   # per channel, from Earth+Moon only
        d["scale"]=scale
        for k,v in raw.items():
            d[k]=v/scale[None,:,None]
        sets[sid]=d
    return sets

def profile_metrics(pred, obs, mask):
    p=pred[mask]; o=obs[mask]
    e=p-o
    r_vec=np.corrcoef(p.ravel(),o.ravel())[0,1]
    r_ch=np.nanmean([np.corrcoef(p[j],o[j])[0,1] for j in range(p.shape[0])])
    return dict(MAE=np.mean(np.abs(e)), RMSE=np.sqrt(np.mean(e**2)), r_vec=r_vec, r_ch=r_ch)

def stride_metrics(gen, obs, mask):
    """distribution-level: SD ratio, variability error, W1 on stride-mean activation (per channel, averaged)."""
    from scipy.stats import wasserstein_distance
    g=gen[:,mask]; o=obs[:,mask]
    sd_g=g.std(0); sd_o=o.std(0)
    sd_ratio=np.mean(sd_g)/np.mean(sd_o)
    var_err=np.mean(np.abs(sd_g-sd_o))
    w1=np.mean([wasserstein_distance(g[:,j].mean(1),o[:,j].mean(1)) for j in range(g.shape[1])])
    return dict(SD_ratio=sd_ratio, var_err=var_err, W1=w1)
