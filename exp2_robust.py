import os
import sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from paths import EXP2, RAW
from exp2_common import *
from scipy.stats import wilcoxon
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
X,M,ch=load(); S=build_sets(X,M,ch); sids=sorted(S); parts=sorted({S[s]["participant"] for s in sids})
GN={"W":"Walking","S":"Skipping","R":"Running"}
# ---------- (2) noise floors ----------
nf=[]
for s,d in S.items():
    mk=d["mask"]; Ma=d["Ma"]; n=len(Ma)
    A,B=Ma[0::2].mean(0),Ma[1::2].mean(0); C,Dh=Ma[:n//2].mean(0),Ma[n//2:].mean(0)
    nf.append(dict(participant=d["participant"],gait=d["gait"],oddeven=np.mean(np.abs(A-B)[mk])/2,firstsecond=np.mean(np.abs(C-Dh)[mk])/2,
                   mse_noise_oe=np.mean(((A-B)[mk])**2)/4, mse_noise_fs=np.mean(((C-Dh)[mk])**2)/4))
NF=pd.DataFrame(nf); pnf=NF.groupby("participant")[["oddeven","firstsecond"]].mean()
print("NOISE FLOOR (MAE units): odd/even", pnf.oddeven.mean().round(3), " first/second half (includes drift)", pnf.firstsecond.mean().round(3))
# ---------- (3) shared vs individual decomposition (MSE), LOPO shared component ----------
dec=[]
for s,d in S.items():
    mk=d["mask"]; g=d["gait"]; p=d["participant"]
    lin=d["Mo"].mean(0)+W_LIN*(d["E"].mean(0)-d["Mo"].mean(0)); r=d["Ma"].mean(0)-lin
    acc=np.zeros((12,256)); cnt=np.zeros(12)
    for t,dt in S.items():
        if dt["participant"]!=p and dt["gait"]==g:
            m=dt["mask"]; lt=dt["Mo"].mean(0)+W_LIN*(dt["E"].mean(0)-dt["Mo"].mean(0)); acc[m]+=(dt["Ma"].mean(0)-lt)[m]; cnt[m]+=1
    rbar=acc/np.maximum(cnt,1)[:,None]
    n=len(d["Ma"]); Ma=d["Ma"]; A,B=Ma[0::2].mean(0),Ma[1::2].mean(0)
    tot=np.mean(r[mk]**2); after=np.mean((r-rbar)[mk]**2); noise=np.mean(((A-B)[mk])**2)/4
    dec.append(dict(participant=p,gait=g,total=tot,shared=tot-after,individual=after-noise,noise=noise))
DC=pd.DataFrame(dec)
print("\nDECOMPOSITION of linear-interpolation error (MSE share, participant-level mean)")
for g in ["W","S","R"]:
    pp=DC[DC.gait==g].groupby("participant")[["total","shared","individual","noise"]].mean()
    f=pp[["shared","individual","noise"]].div(pp.total,axis=0)
    print(f"  {GN[g]:9s} shared {f.shared.mean()*100:5.1f}%  individual {f.individual.mean()*100:5.1f}%  noise {f.noise.mean()*100:4.1f}%  (n={len(pp)})")
pp=DC.groupby("participant")[["total","shared","individual","noise"]].sum(); f=pp[["shared","individual","noise"]].div(pp.total,axis=0)
print(f"  {'All':9s} shared {f.shared.mean()*100:5.1f}%  individual {f.individual.mean()*100:5.1f}%  noise {f.noise.mean()*100:4.1f}%")
DC.to_csv(f"{EXP2}/decomposition_by_set.csv",index=False)
# ---------- (4) widened ridge grid (nested, same folds) ----------
G={"W":0,"S":1,"R":2}
def feats(d):
    E,Mo=d["E"].mean(0),d["Mo"].mean(0); mk=d["mask"][:,None]; E,Mo=np.where(mk,E,0),np.where(mk,Mo,0)
    lin=Mo+W_LIN*(E-Mo); oh=np.zeros(3); oh[G[d["gait"]]]=1
    return np.concatenate([(E-Mo).ravel(),lin.ravel()]),oh,lin
def fitpred(tr,te,a,n):
    F=[];O=[];Y=[]
    for d in tr:
        f,oh,lin=feats(d); F.append(f); O.append(oh); Y.append(np.where(d["mask"][:,None],d["Ma"].mean(0)-lin,0).ravel())
    F,O,Y=map(np.array,(F,O,Y)); k=min(n,len(F)-1); pca=PCA(k).fit(F)
    mdl=Ridge(alpha=a).fit(np.hstack([pca.transform(F),10*O]),Y)
    out=[]
    for d in te:
        f,oh,lin=feats(d); out.append(lin+mdl.predict(np.hstack([pca.transform(f[None]),10*oh[None]])).reshape(12,256))
    return out
grid=[(a,n) for a in [10,100,1e3,1e4,1e5,1e6,1e7] for n in [3,5,10,20]]
rr=[]; chosen=[]
for p in parts:
    test=[S[s] for s in sids if S[s]["participant"]==p]; non=[S[s] for s in sids if S[s]["participant"]!=p]
    inner=sorted({d["participant"] for d in non}); best=None; bm=np.inf
    for a,n in grid:
        ms=[]
        for q in inner:
            tr=[d for d in non if d["participant"]!=q]; te=[d for d in non if d["participant"]==q]
            ms+= [profile_metrics(pr,d["Ma"].mean(0),d["mask"])["MAE"] for d,pr in zip(te,fitpred(tr,te,a,n))]
        if np.mean(ms)<bm: best,bm=(a,n),np.mean(ms)
    chosen.append(best)
    for d,pr in zip(test,fitpred(non,test,*best)):
        rr.append(dict(participant=p,MAE=profile_metrics(pr,d["Ma"].mean(0),d["mask"])["MAE"]))
RR=pd.DataFrame(rr).groupby("participant").MAE.mean()
print("\nWIDENED RIDGE GRID: chosen", sorted(set(chosen)), " MAE", RR.mean().round(4))
P=pd.read_csv(f"{EXP2}/exp2_all_results_by_participant.csv").pivot(index="participant",columns="method",values="MAE")
dd=P["Diffusion (mean of samples)"]-RR
print("  diffusion vs widened ridge: mean diff", dd.mean().round(4), "wins", int((dd<0).sum()),"/11 p=", round(wilcoxon(P["Diffusion (mean of samples)"],RR,method="exact").pvalue,4))
RR.to_csv(f"{EXP2}/ridge_widened_by_participant.csv")
# ---------- (5) stride duration prediction ----------
dur=M.groupby(["set_id","participant","gait","speed","gravity"]).duration_s.mean().unstack().reset_index()
pr=[]
for _,row in dur.iterrows():
    oth=dur[(dur.participant!=row.participant)&(dur.gait==row.gait)]
    lin=row[0.17]+W_LIN*(row[1.0]-row[0.17])
    w=np.sum((oth[1.0]-oth[0.17])*(oth[0.38]-oth[0.17]))/np.sum((oth[1.0]-oth[0.17])**2)
    res=np.mean(oth[0.38]-(oth[0.17]+W_LIN*(oth[1.0]-oth[0.17])))
    pr.append(dict(participant=row.participant,gait=row.gait,obs=row[0.38],linear=lin,learned_w=row[0.17]+w*(row[1.0]-row[0.17]),
                   lin_plus_res=lin+res,population=oth[0.38].mean(),earth=row[1.0]))
PR=pd.DataFrame(pr)
print("\nSTRIDE DURATION PREDICTION: mean absolute error (ms), participant-level")
for m in ["linear","learned_w","lin_plus_res","population","earth"]:
    PR[m+"_err"]=1000*np.abs(PR[m]-PR.obs)
E=PR.groupby("participant")[[m+"_err" for m in ["linear","learned_w","lin_plus_res","population","earth"]]].mean()
print(E.mean().round(1).to_string())
print(PR.groupby("gait")[[m+"_err" for m in ["linear","learned_w","lin_plus_res","population","earth"]]].mean().round(1))
PR.to_csv(f"{EXP2}/duration_prediction.csv",index=False)
