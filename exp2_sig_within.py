import os
"""Within-level identification reference (Mars odd strides -> Mars even strides) and per-participant spread."""
import sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from paths import EXP2, RAW
from exp2_common import *
from sklearn.svm import LinearSVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
X,M,ch=load(); S=build_sets(X,M,ch); rng=np.random.default_rng(3)
def feats(A,mask):
    A=A/np.maximum(A.mean(axis=(0,2),keepdims=True),1e-9); A=A.reshape(len(A),12,64,4).mean(3); A[:,~mask]=0
    return A.reshape(len(A),-1)
clf=lambda: make_pipeline(StandardScaler(),LinearSVC(C=0.01,max_iter=20000))
def boot(pa): pa=np.array(pa); b=[pa[rng.integers(0,len(pa),len(pa))].mean() for _ in range(10000)]; return np.percentile(b,[2.5,97.5])
rows=[]
for g,lab in [("W","Walking"),("R","Running"),("S","Skipping")]:
    sets={}
    for s,d in S.items():
        if d["gait"]!=g: continue
        p=d["participant"]
        if p not in sets or len(d["Ma"])>len(S[sets[p]]["Ma"]): sets[p]=s
    parts=sorted(sets)
    def data(key):
        Xs,ys=[],[]
        for i,p in enumerate(parts):
            d=S[sets[p]]; f=feats(d[key].copy(),d["mask"]); Xs.append(f); ys+=[i]*len(f)
        return np.concatenate(Xs),np.array(ys)
    XE,yE=data("E"); XMo,yMo=data("Mo"); XMa,yMa=data("Ma")
    tr=np.zeros(len(yMa),bool)
    for i in range(len(parts)): idx=np.where(yMa==i)[0]; tr[idx[0::2]]=True
    m=clf().fit(XMa[tr],yMa[tr]); pw=[(m.predict(XMa[~tr][yMa[~tr]==i])==i).mean() for i in range(len(parts))]
    m2=clf().fit(np.vstack([XE,XMo]),np.concatenate([yE,yMo])); pa=[(m2.predict(XMa[yMa==i])==i).mean() for i in range(len(parts))]
    m3=clf().fit(XMo,yMo); pm=[(m3.predict(XMa[yMa==i])==i).mean() for i in range(len(parts))]
    lo,hi=boot(pw)
    rows.append(dict(gait=lab,n=len(parts),within=np.mean(pw),within_lo=lo,within_hi=hi,within_min=min(pw),
                     EM_mean=np.mean(pa),EM_median=np.median(pa),EM_min=min(pa),EM_max=max(pa),EM_over50=int(np.sum(np.array(pa)>0.5)),
                     MoMa_median=np.median(pm),MoMa_min=min(pm),MoMa_over50=int(np.sum(np.array(pm)>0.5))))
R=pd.DataFrame(rows); print(R.round(3).to_string(index=False)); R.to_csv(f"{EXP2}/signature_within_level.csv",index=False)
