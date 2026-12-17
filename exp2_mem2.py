import os
import sys, glob, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from paths import EXP2, RAW
from exp2_common import *
from scipy.stats import wilcoxon
RES=f"{EXP2}/res_main"
X,M,ch=load(); S=build_sets(X,M,ch); sids=sorted(S)
parts=sorted({S[s]["participant"] for s in sids}); rng=np.random.default_rng(11)
def nn(A,B,mk,exclude_self=False):
    a=A[:,mk].reshape(len(A),-1); b=B[:,mk].reshape(len(B),-1)
    d2=(a**2).sum(1)[:,None]+(b**2).sum(1)[None]-2*a@b.T
    if exclude_self: np.fill_diagonal(d2,np.inf)
    return np.sqrt(np.maximum(d2,0).min(1)/a.shape[1])
rows=[]
for f in sorted(glob.glob(f"{RES}/fold_*")):
    fi=int(os.path.basename(f).split("_")[1]); p=os.path.basename(f).split("_",2)[2]; vp=parts[fi%len(parts)]
    train=[S[s] for s in sids if S[s]["participant"] not in (p,vp)]
    for s in [s for s in sids if S[s]["participant"]==p]:
        d=S[s]; mk=d["mask"]; Ma=d["Ma"]
        gen=np.load(f"{f}/gen_diffusion_{s}.npy").astype(np.float32)
        det=np.load(f"{f}/pred_deterministic_{s}.npy")
        dev=np.concatenate([d["E"]-d["E"].mean(0), d["Mo"]-d["Mo"].mean(0)])
        alt=det[None]+dev[rng.integers(0,len(dev),128)]
        trM=np.concatenate([t["Ma"] for t in train if t["gait"]==d["gait"]])
        # smoothness: mean abs first difference (real strides contain more fine-scale fluctuation?)
        rough=lambda A: np.mean(np.abs(np.diff(A[:,mk],axis=2)))
        rows.append(dict(participant=p, diff=np.median(nn(gen,trM,mk)), alt=np.median(nn(alt,trM,mk)),
                         real=np.median(nn(Ma,trM,mk)), real_within=np.median(nn(Ma,Ma,mk,True)),
                         gen_within=np.median(nn(gen,gen,mk,True)),
                         rough_gen=rough(gen), rough_real=rough(Ma), rough_alt=rough(alt)))
P=pd.DataFrame(rows).groupby("participant").mean()
print(P.mean().round(3))
print("diffusion vs other-generator NN-to-train: diffusion closer in",int((P['diff']<P.alt).sum()),"/11 p=",round(wilcoxon(P['diff'],P.alt,method='exact').pvalue,4))
print("min over participants of (diffusion NN-to-train / real within-person NN):", round((P['diff']/P.real_within).min(),2))
