import os
import sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from paths import EXP2, RAW
from exp2_common import *
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
X,M,ch=load(); S=build_sets(X,M,ch)
sids=sorted(S); parts=sorted({S[s]["participant"] for s in sids})
G={"W":0,"S":1,"R":2}
def feats(d):
    E,Mo=d["E"].mean(0),d["Mo"].mean(0); mk=d["mask"][:,None]
    lin=Mo+W_LIN*(E-Mo)
    return np.where(mk,E,0), np.where(mk,Mo,0), lin
res={}
for alpha in [1,10,100,1000]:
  for ncomp in [5,10]:
    maes=[]
    for p in parts:
        test=[s for s in sids if S[s]["participant"]==p]; train=[s for s in sids if S[s]["participant"]!=p]
        Xtr=[];Ytr=[];Mtr=[]
        for t in train:
            d=S[t]; E,Mo,lin=feats(d); Ma=d["Ma"].mean(0)
            r=np.where(d["mask"][:,None],Ma-lin,0)
            oh=np.zeros(3); oh[G[d["gait"]]]=1
            Xtr.append(np.concatenate([(E-Mo).ravel(),lin.ravel()])); Ytr.append(r.ravel()); Mtr.append(oh)
        Xtr=np.array(Xtr);Ytr=np.array(Ytr);Mtr=np.array(Mtr)
        pca=PCA(ncomp).fit(Xtr); Z=np.hstack([pca.transform(Xtr),Mtr*10])
        mdl=Ridge(alpha=alpha).fit(Z,Ytr)
        pm=[]
        for s in test:
            d=S[s]; E,Mo,lin=feats(d); oh=np.zeros(3); oh[G[d["gait"]]]=1
            z=np.hstack([pca.transform(np.concatenate([(E-Mo).ravel(),lin.ravel()])[None]),oh[None]*10])
            pred=lin+mdl.predict(z).reshape(12,256)
            pm.append(profile_metrics(pred,d["Ma"].mean(0),d["mask"])["MAE"])
        maes.append(np.mean(pm))
    res[(alpha,ncomp)]=np.mean(maes)
for k,v in res.items(): print(k, round(v,4))
