import os
import sys, json, glob, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from paths import EXP2, RAW
from exp2_common import *
from scipy.stats import wilcoxon
RES=f"{EXP2}/res_main"
X,M,ch=load()
# rebuild sets EXACTLY as Colab (same rng seed for bootstrap not needed for metrics)
S=build_sets(X,M,ch)
R=pd.read_csv(f"{RES}/results_by_set.csv")
parts=sorted(R.participant.unique()); sids=sorted(S)
rng=np.random.default_rng(7)
extra=[]
ver=[]
for f in sorted(glob.glob(f"{RES}/fold_*")):
    fi=int(os.path.basename(f).split("_")[1]); p=os.path.basename(f).split("_",2)[2]
    vp=parts[fi % len(parts)]
    nontest=[S[s] for s in sids if S[s]["participant"]!=p]
    for s in [s for s in sids if S[s]["participant"]==p]:
        d=S[s]; mk=d["mask"]; Ma=d["Ma"]
        gen=np.load(f"{f}/gen_diffusion_{s}.npy").astype(np.float32)
        det=np.load(f"{f}/pred_deterministic_{s}.npy")
        # independent verification of Colab metric
        ver.append(dict(set_id=s, mae_local=profile_metrics(gen.mean(0),Ma.mean(0),mk)["MAE"],
                        mae_colab=R[(R.set_id==s)&(R.method=="Diffusion (mean of samples)")].MAE.iloc[0]))
        # population mean baseline (others' Mars, same gait)
        acc=np.zeros((12,256)); cnt=np.zeros(12)
        for t in nontest:
            if t["gait"]==d["gait"]:
                m=t["mask"]; acc[m]+=t["Ma"].mean(0)[m]; cnt[m]+=1
        pop=acc/np.maximum(cnt,1)[:,None]
        extra.append(dict(fold=fi,participant=p,set_id=s,gait=d["gait"],method="Population mean (no own shape)",**profile_metrics(pop,Ma.mean(0),mk)))
        # deterministic + own variability (generative competitor)
        dev=np.concatenate([d["E"]-d["E"].mean(0), d["Mo"]-d["Mo"].mean(0)])
        g2=det[None]+dev[rng.integers(0,len(dev),128)]
        extra.append(dict(fold=fi,participant=p,set_id=s,gait=d["gait"],method="Deterministic + own variability",
                          **profile_metrics(g2.mean(0),Ma.mean(0),mk),**stride_metrics(g2,Ma,mk)))
V=pd.DataFrame(ver); print("verification max |diff|:", (V.mae_local-V.mae_colab).abs().max())
R2=pd.concat([R,pd.DataFrame(extra)],ignore_index=True)
R2.to_csv(f"{EXP2}/exp2_all_results_by_set.csv",index=False)
P=R2.groupby(["method","participant"]).mean(numeric_only=True).reset_index()
P.to_csv(f"{EXP2}/exp2_all_results_by_participant.csv",index=False)
cols=["MAE","RMSE","r_vec","r_ch","SD_ratio","var_err","W1"]
print(P.groupby("method")[cols].mean().sort_values("MAE").round(3).to_string())
piv=P.pivot(index="participant",columns="method",values="MAE")
D="Diffusion (mean of samples)"
def boot_ci(x,B=10000,seed=1):
    r=np.random.default_rng(seed); x=np.asarray(x); m=[np.mean(x[r.integers(0,len(x),len(x))]) for _ in range(B)]
    return np.percentile(m,[2.5,97.5])
def rbc(x):  # matched-pairs rank-biserial
    x=np.asarray(x); x=x[x!=0]; rk=pd.Series(np.abs(x)).rank().values
    return (rk[x>0].sum()-rk[x<0].sum())/rk.sum()
print("\nPaired comparisons (diffusion minus other; negative = diffusion better)")
out=[]
for m in ["Ridge (nested CV)","Deterministic U-Net","Population mean (no own shape)","Linear + mean residual","Linear interpolation","Simple generator (lin+res+own variability)","Deterministic + own variability","Moon-only"]:
    diff=piv[D]-piv[m]; st=wilcoxon(piv[D],piv[m],method="exact")
    lo,hi=boot_ci(diff)
    out.append(dict(comparison=f"Diffusion vs {m}",mean_diff=diff.mean(),ci_lo=lo,ci_hi=hi,wins=int((diff<0).sum()),p=st.pvalue,rank_biserial=-rbc(diff)))
O=pd.DataFrame(out); print(O.round(4).to_string(index=False))
O.to_csv(f"{EXP2}/exp2_paired_tests.csv",index=False)
print("\nBy gait (MAE, set-level mean):")
print(R2.groupby(["method","gait"]).MAE.mean().unstack().loc[[D,"Deterministic U-Net","Ridge (nested CV)","Linear + mean residual","Population mean (no own shape)","Linear interpolation"]].round(3))
print("\nPer participant MAE:"); print(piv[[D,"Deterministic U-Net","Ridge (nested CV)","Population mean (no own shape)","Linear interpolation"]].round(3))
