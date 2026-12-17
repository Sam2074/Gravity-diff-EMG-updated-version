import os
import sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from paths import EXP2, RAW
from exp2_common import *
from sklearn.svm import LinearSVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
X,M,ch=load(); S=build_sets(X,M,ch)
GN={"W":"Walking","S":"Skipping","R":"Running"}
def feats(A,mask):
    # per-recording, per-channel amplitude normalisation (removes electrode gain): divide by that recording's channel mean
    A=A/np.maximum(A.mean(axis=(0,2),keepdims=True),1e-9)
    A=A.reshape(len(A),12,64,4).mean(3)            # downsample 256 -> 64
    A[:,~mask]=0
    return A.reshape(len(A),-1)
rows=[]
for g in ["W","S","R"]:
    # one set per participant per gait (walking: the speed with most strides)
    sets={}
    for s,d in S.items():
        if d["gait"]!=g: continue
        p=d["participant"]
        if p not in sets or len(d["Ma"])>len(S[sets[p]]["Ma"]): sets[p]=s
    parts=sorted(sets)
    def data(key):
        Xs,ys=[],[]
        for i,p in enumerate(parts):
            d=S[sets[p]]; f=feats(d[key].copy(),d["mask"]); Xs.append(f); ys+= [i]*len(f)
        return np.concatenate(Xs),np.array(ys)
    XE,yE=data("E"); XMo,yMo=data("Mo"); XMa,yMa=data("Ma")
    clf=lambda: make_pipeline(StandardScaler(),LinearSVC(C=0.01,max_iter=20000))
    # train Earth+Moon -> test Mars (new gravity level)
    m=clf().fit(np.vstack([XE,XMo]),np.concatenate([yE,yMo])); acc_EMo_Ma=(m.predict(XMa)==yMa).mean()
    # train Earth -> test Moon (larger gravity jump)
    m2=clf().fit(XE,yE); acc_E_Mo=(m2.predict(XMo)==yMo).mean()
    # within-condition reference: Mars odd strides -> Mars even strides
    idx=np.arange(len(yMa)); tr=idx%2==0
    m3=clf().fit(XMa[tr],yMa[tr]); acc_within=(m3.predict(XMa[~tr])==yMa[~tr]).mean()
    # per-participant accuracy for Earth+Moon -> Mars
    pa=[(m.predict(XMa[yMa==i])==i).mean() for i in range(len(parts))]
    rows.append(dict(gait=GN[g],n_people=len(parts),chance=1/len(parts),within_Mars=acc_within,Earth_to_Moon=acc_E_Mo,
                     EarthMoon_to_Mars=acc_EMo_Ma,min_person=min(pa),people_above_50pct=int(np.sum(np.array(pa)>0.5))))
R=pd.DataFrame(rows); print(R.round(3).to_string(index=False))
R.to_csv(f"{EXP2}/signature_identification.csv",index=False)
