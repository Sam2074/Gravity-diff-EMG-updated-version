import os
import sys, time; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from paths import EXP2, RAW
from exp2_common import *
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NearestCentroid
from sklearn.preprocessing import StandardScaler, Normalizer
from sklearn.pipeline import make_pipeline
import warnings; warnings.filterwarnings("ignore")
X,M,ch=load(); S=build_sets(X,M,ch)
GN={"W":"Walking","S":"Skipping","R":"Running"}
rng=np.random.default_rng(2026)
def feats(A,mask,kind):
    A=A.copy()
    if kind=="gain":   A=A/np.maximum(A.mean(axis=(0,2),keepdims=True),1e-9)      # recording-level gain removed
    if kind=="shape":  A=A/np.maximum(A.max(axis=2,keepdims=True),1e-9)          # every stride & channel scaled to its own peak
    A=A.reshape(len(A),12,64,4).mean(3); A[:,~mask]=0
    return A.reshape(len(A),-1)
CLF={"LinearSVM":lambda: make_pipeline(StandardScaler(),LinearSVC(C=0.01,max_iter=20000)),
     "Logistic":lambda: make_pipeline(StandardScaler(),LogisticRegression(C=0.01,max_iter=3000)),
     "NearestCentroid":lambda: make_pipeline(StandardScaler(),Normalizer(),NearestCentroid())}
def pick_sets(g):
    sets={}
    for s,d in S.items():
        if d["gait"]!=g: continue
        p=d["participant"]
        if p not in sets or len(d["Ma"])>len(S[sets[p]]["Ma"]): sets[p]=s
    return sets
def build(sets,parts,key,kind):
    Xs,ys=[],[]
    for i,p in enumerate(parts):
        d=S[sets[p]]; f=feats(d[key],d["mask"],kind); Xs.append(f); ys+=[i]*len(f)
    return np.concatenate(Xs),np.array(ys)
def per_person_acc(m,Xt,yt,n):
    pr=m.predict(Xt); return np.array([(pr[yt==i]==i).mean() for i in range(n)])
def boot_ci(a,B=5000):
    r=np.random.default_rng(1); return np.percentile([a[r.integers(0,len(a),len(a))].mean() for _ in range(B)],[2.5,97.5])
rows=[]
for g in ["W","S","R"]:
    sets=pick_sets(g); parts=sorted(sets); n=len(parts)
    for kind in ["gain","shape"]:
        D={k:build(sets,parts,k,kind) for k in ["E","Mo","Ma"]}
        # half-size Earth+Moon (matches single-level training size)
        hE=np.concatenate([np.where(D["E"][1]==i)[0][::2] for i in range(n)]); hM=np.concatenate([np.where(D["Mo"][1]==i)[0][::2] for i in range(n)])
        scen={"Earth+Moon -> Mars":(np.vstack([D["E"][0],D["Mo"][0]]),np.concatenate([D["E"][1],D["Mo"][1]]),"Ma"),
              "Earth+Moon (half) -> Mars":(np.vstack([D["E"][0][hE],D["Mo"][0][hM]]),np.concatenate([D["E"][1][hE],D["Mo"][1][hM]]),"Ma"),
              "Earth -> Mars":(D["E"][0],D["E"][1],"Ma"),"Moon -> Mars":(D["Mo"][0],D["Mo"][1],"Ma"),
              "Earth -> Moon":(D["E"][0],D["E"][1],"Mo"),"Moon -> Earth":(D["Mo"][0],D["Mo"][1],"E")}
        for cname,cf in CLF.items():
            for sname,(Xtr,ytr,tk) in scen.items():
                m=cf().fit(Xtr,ytr); a=per_person_acc(m,*D[tk],n); lo,hi=boot_ci(a)
                rows.append(dict(gait=GN[g],features=kind,classifier=cname,scenario=sname,n=n,chance=1/n,acc=a.mean(),ci_lo=lo,ci_hi=hi,min_person=a.min()))
R=pd.DataFrame(rows); R.to_csv(f"{EXP2}/signature_controls.csv",index=False)
pd.set_option("display.width",200)
piv=R.pivot_table(index=["gait","features","scenario"],columns="classifier",values="acc").round(2)
print(piv.to_string())
