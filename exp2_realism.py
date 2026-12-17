import os
import sys, glob, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from paths import EXP2, RAW
from exp2_common import *
from scipy.stats import wilcoxon, wasserstein_distance
RES=f"{EXP2}/res_main"
X,M,ch=load(); S=build_sets(X,M,ch); sids=sorted(S)
parts=sorted({S[s]["participant"] for s in sids})
rng=np.random.default_rng(11)
rows=[]; mem=[]
def nn_dist(A,B,mk):
    # RMS distance over valid channels; A (n,12,256), B (m,12,256)
    a=A[:,mk].reshape(len(A),-1); b=B[:,mk].reshape(len(B),-1)
    d2=(a**2).sum(1)[:,None]+(b**2).sum(1)[None]-2*a@b.T
    return np.sqrt(np.maximum(d2,0).min(1)/a.shape[1])
for f in sorted(glob.glob(f"{RES}/fold_*")):
    fi=int(os.path.basename(f).split("_")[1]); p=os.path.basename(f).split("_",2)[2]
    vp=parts[fi % len(parts)]
    train=[S[s] for s in sids if S[s]["participant"] not in (p,vp)]
    for s in [s for s in sids if S[s]["participant"]==p]:
        d=S[s]; mk=d["mask"]; Ma=d["Ma"]
        gen=np.load(f"{f}/gen_diffusion_{s}.npy").astype(np.float32)
        det=np.load(f"{f}/pred_deterministic_{s}.npy")
        dev=np.concatenate([d["E"]-d["E"].mean(0), d["Mo"]-d["Mo"].mean(0)])
        alt=det[None]+dev[rng.integers(0,len(dev),128)]
        for name,G in [("Diffusion",gen),("Deterministic + own variability",alt)]:
            sdg=G[:,mk].std(0); sdo=Ma[:,mk].std(0)
            r_sd=np.nanmean([np.corrcoef(sdg[j],sdo[j])[0,1] for j in range(sdg.shape[0])])
            md_g=(G[:,mk].max(2)-G[:,mk].min(2)).mean(); md_o=(Ma[:,mk].max(2)-Ma[:,mk].min(2)).mean()
            rows.append(dict(participant=p,set_id=s,gait=d["gait"],method=name,
                             abs_log_sd_ratio=abs(np.log(sdg.mean()/sdo.mean())), sd_ratio=sdg.mean()/sdo.mean(),
                             var_err=np.mean(np.abs(sdg-sdo)), r_sd_profile=r_sd,
                             W1=np.mean([wasserstein_distance(G[:,mk][:,j].mean(1),Ma[:,mk][:,j].mean(1)) for j in range(mk.sum())]),
                             mod_depth_ratio=md_g/md_o))
        # memorization: training Mars strides of same gait
        trM=np.concatenate([t["Ma"] for t in train if t["gait"]==d["gait"]])
        dg=nn_dist(gen,trM,mk); dr=nn_dist(Ma,trM,mk)
        # how close generated strides are to the test person's own real Mars strides
        dgr=nn_dist(gen,Ma,mk)
        mem.append(dict(participant=p,set_id=s,gait=d["gait"],gen_to_train=np.median(dg),real_to_train=np.median(dr),
                        gen_to_train_min=dg.min(), real_to_train_min=dr.min(), gen_to_testreal=np.median(dgr),
                        frac_gen_closer_than_any_real=np.mean(dg<dr.min())))
Rz=pd.DataFrame(rows); Mm=pd.DataFrame(mem)
Rz.to_csv(f"{EXP2}/exp2_realism_by_set.csv",index=False); Mm.to_csv(f"{EXP2}/exp2_memorization_by_set.csv",index=False)
Pz=Rz.groupby(["method","participant"]).mean(numeric_only=True)
print(Pz.groupby("method").mean().round(3).T)
for met in ["abs_log_sd_ratio","var_err","r_sd_profile","W1"]:
    a=Pz.loc["Diffusion"][met]; b=Pz.loc["Deterministic + own variability"][met]
    better=(a>b) if met=="r_sd_profile" else (a<b)
    print(f"{met:18s} diffusion better in {int(better.sum())}/11, p={wilcoxon(a,b,method='exact').pvalue:.4f}")
print("\nMemorization (median RMS distance, normalized units):")
Pm=Mm.groupby("participant").mean(numeric_only=True)
print(Pm.mean().round(3))
print("gen closer to train than real is, in", int((Pm.gen_to_train<Pm.real_to_train).sum()),"/11 participants; p=",
      round(wilcoxon(Pm.gen_to_train,Pm.real_to_train,method='exact').pvalue,4))
