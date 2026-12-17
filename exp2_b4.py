import os
import sys, glob, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from paths import EXP2, RAW
from exp2_common import *
from scipy.stats import wilcoxon
X,M,ch=load(); S=build_sets(X,M,ch)
A=pd.read_csv(f"{EXP2}/res_abl/results_by_set.csv")
# verify ablation diffusion MAE from saved samples
ver=[]
for f in sorted(glob.glob(f"{EXP2}/res_abl/fold_*/gen_diffusion_noown_*.npy")):
    sid=os.path.basename(f)[len("gen_diffusion_noown_"):-4]; d=S[sid]
    g=np.load(f).astype(np.float32)
    ver.append(abs(profile_metrics(g.mean(0),d["Ma"].mean(0),d["mask"])["MAE"]-A[(A.set_id==sid)&(A.method=="Diffusion, no own Earth/Moon")].MAE.iloc[0]))
print("verification max diff", max(ver), "n sets", len(ver))
R=pd.read_csv(f"{EXP2}/exp2_all_results_by_set.csv")
noown=A[A.method=="Diffusion, no own Earth/Moon"]
R=pd.concat([R,noown],ignore_index=True); R.to_csv(f"{EXP2}/exp2_all_results_by_set.csv",index=False)
P=R.groupby(["method","participant"]).mean(numeric_only=True).reset_index()
P.to_csv(f"{EXP2}/exp2_all_results_by_participant.csv",index=False)
piv=P.pivot(index="participant",columns="method",values="MAE")
D="Diffusion (mean of samples)"
def boot(x,B=10000):
    r=np.random.default_rng(1); x=np.asarray(x); return np.percentile([x[r.integers(0,len(x),len(x))].mean() for _ in range(B)],[2.5,97.5])
rows=[]
for m in ["Diffusion, no own Earth/Moon","Deterministic U-Net","Population mean (no own shape)"]:
    diff=piv[D]-piv[m]; st=wilcoxon(piv[D],piv[m],method="exact"); lo,hi=boot(diff)
    rows.append(dict(comparison=f"Diffusion vs {m}",mean_diff=diff.mean(),ci_lo=lo,ci_hi=hi,wins=int((diff<0).sum()),p=st.pvalue))
T=pd.DataFrame(rows).sort_values("p").reset_index(drop=True)
k=len(T); adj=[]; run=0
for i,p in enumerate(T.p): run=max(run,min(1,(k-i)*p)); adj.append(run)
T["p_holm"]=adj
print(T.round(4).to_string(index=False))
print("\nper participant:"); print(piv[[D,"Diffusion, no own Earth/Moon","Population mean (no own shape)"]].round(3))
print("\nby gait:"); print(R[R.method.isin([D,"Diffusion, no own Earth/Moon","Population mean (no own shape)","Linear interpolation"])].groupby(["method","gait"]).MAE.mean().unstack().round(3))
print("\nSD ratio participant mean:", P[P.method==D].SD_ratio.mean().round(3), P[P.method=="Diffusion, no own Earth/Moon"].SD_ratio.mean().round(3))
