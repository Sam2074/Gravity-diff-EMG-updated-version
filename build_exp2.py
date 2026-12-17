import os
"""Build Experiment 2 dataset: all matched Earth/Moon/Mars sets (walk, skip, run), TEND/TEND2 recordings.
Pipeline identical to Experiment 1 (verified to reproduce its strides exactly)."""
import sys, re, json; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from paths import EXP2, RAW
from rparse import *
import numpy as np, pandas as pd
from scipy.signal import butter, filtfilt
obj, r = read_rdata(RAW)
D = obj[0][1]; names = D.names()
fs=2000
bh,ah=butter(2,50/(fs/2),"high"); bl,al=butter(2,20/(fs/2),"low")
MUS=["VL","ST","BF","TA","GM","SO"]
ROLE_CH=[f"LEAD_{m}" for m in MUS]+[f"TRAIL_{m}" for m in MUS]
recs=[]
for nm in names:
    m=re.match(r"MOLO_(L_\d+)_(\w+?)_([WSR])_([\d.]+)ms_([\d.]+)g_(\w+)$", nm)
    recs.append(dict(rec=nm, part=m.group(1), code1=m.group(2), gait=m.group(3), speed=float(m.group(4)), g=float(m.group(5)), typ=m.group(6)))
R=pd.DataFrame(recs)
R=R[R.typ.isin(["TEND","TEND2"])]
sets=[]
for (p,ga,sp),grp in R.groupby(["part","gait","speed"]):
    if sorted(grp.g.tolist())==[0.17,0.38,1.0]:
        sets.append((p,ga,sp,grp))
print("n sets", len(sets))
Xs=[]; meta=[]
for si,(p,ga,sp,grp) in enumerate(sets):
    set_id=f"{p}_{ga}_{sp:.2f}"
    for _,row in grp.sort_values("g").iterrows():
        rec=D[names.index(row.rec)]; emg=rec["emg"]; cn=emg.names()
        t=np.asarray(emg["time"].data,float)
        td=np.asarray(rec["cycles"][0].data,float)
        lead_side = "LEFT" if any(c.startswith("LEAD_LEFT") for c in cn) else "RIGHT"
        env=np.zeros((12,len(t))); rail=np.zeros((12,len(t)),bool)
        for j,rc in enumerate(ROLE_CH):
            role,mu=rc.split("_")
            side = lead_side if role=="LEAD" else ("RIGHT" if lead_side=="LEFT" else "LEFT")
            c=f"{role}_{side}_{mu}"
            x=np.asarray(emg[c].data,float)
            rail[j]=np.abs(x)>=4.999
            y=filtfilt(bh,ah,x); y=np.abs(y); y=filtfilt(bl,al,y); y[y<0]=0
            env[j]=y
        for k in range(len(td)-1):
            a,b=td[k],td[k+1]
            i0=int(np.argmin(np.abs(t-a))); i1=int(np.argmin(np.abs(t-b)))
            s=env[:,i0:i1+1]; L=s.shape[1]
            xi=np.linspace(0,L-1,256)
            v=np.stack([np.interp(xi,np.arange(L),s[j]) for j in range(12)])
            Xs.append(v.astype(np.float32))
            railk=rail[:,i0:i1+1].any(axis=1)
            meta.append(dict(set_id=set_id, participant=p, sex=("F" if row.code1=="W" else "M"), gait=ga, speed=sp,
                             gravity=row.g, recording=row.rec, rec_type=row.typ, lead_side=lead_side, stride=k+1,
                             td_start=a, td_end=b, duration_s=b-a, n_samples=L,
                             rail_any=bool(railk.any()), rail_channels=";".join(ROLE_CH[j] for j in np.where(railk)[0])))
X=np.stack(Xs); M=pd.DataFrame(meta)
np.save(f"{EXP2}/exp2_X_raw.npy", X)
M.to_csv(f"{EXP2}/exp2_metadata.csv", index=False)
json.dump(ROLE_CH, open(f"{EXP2}/exp2_channels.json","w"))
print(X.shape)
print(M.groupby(["gait","speed"]).set_id.nunique())
print(M.groupby(["gait","gravity"]).size().unstack())
print("participants", sorted(M.participant.unique()), M.participant.nunique())
print("rail strides:", M.rail_any.sum(), "of", len(M))
print(M[M.rail_any].groupby(["set_id","gravity"]).size())
print(M.groupby(["gait","gravity"]).duration_s.describe()[["mean","min","max"]])
