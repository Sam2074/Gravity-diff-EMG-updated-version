import os
import sys, glob, os, json; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from paths import EXP2, RAW
from exp2_common import *
from scipy.stats import wilcoxon
X,M,ch=load(); S=build_sets(X,M,ch)
L=pd.concat([pd.read_csv(f"{EXP2}/res_long{k}/results_by_set.csv") for k in (1,2)],ignore_index=True)
assert L.set_id.nunique()==33, L.set_id.nunique()
d=[]
for k in (1,2):
    for f in glob.glob(f"{EXP2}/res_long{k}/fold_*/gen_diffusion_long800_*.npy"):
        sid=os.path.basename(f)[len("gen_diffusion_long800_"):-4]; g=np.load(f).astype(np.float32); dd=S[sid]
        d.append(abs(profile_metrics(g.mean(0),dd["Ma"].mean(0),dd["mask"])["MAE"]-L[(L.set_id==sid)&(L.method=="Diffusion, 800 epochs")].MAE.iloc[0]))
print("verification: max diff",max(d),"over",len(d),"sets")
long=L[L.method=="Diffusion, 800 epochs"]
R=pd.read_csv(f"{EXP2}/exp2_all_results_by_set.csv")
R=pd.concat([R[R.method!="Diffusion, 800 epochs"],long],ignore_index=True); R.to_csv(f"{EXP2}/exp2_all_results_by_set.csv",index=False)
P=R.groupby(["method","participant"]).mean(numeric_only=True).reset_index(); P.to_csv(f"{EXP2}/exp2_all_results_by_participant.csv",index=False)
piv=P.pivot(index="participant",columns="method",values="MAE")
D4,D8="Diffusion (mean of samples)","Diffusion, 800 epochs"
def boot(x,B=10000):
    r=np.random.default_rng(1); x=np.asarray(x); return np.percentile([x[r.integers(0,len(x),len(x))].mean() for _ in range(B)],[2.5,97.5])
tab=piv[[D4,D8,"Ridge (nested CV)","Deterministic U-Net","Population mean (no own shape)"]].copy(); tab["change"]=tab[D8]-tab[D4]
print(tab.round(3)); print("means:"); print(tab.mean().round(4))
for a,b in [(D8,D4),(D8,"Ridge (nested CV)"),(D8,"Deterministic U-Net"),(D8,"Population mean (no own shape)"),(D4,"Ridge (nested CV)")]:
    x=piv[a]-piv[b]; lo,hi=boot(x)
    print(f"{a:28s} vs {b:32s} mean {x.mean():+.4f} [{lo:+.4f},{hi:+.4f}] better {int((x<0).sum())}/11 p={wilcoxon(piv[a],piv[b],method='exact').pvalue:.4f}")
print("relative change 800 vs 400: %.1f%%"%(100*(piv[D8]/piv[D4]-1).mean()))
sm=P[P.method==D8][["SD_ratio","var_err","W1"]].mean(); s4=P[P.method==D4][["SD_ratio","var_err","W1"]].mean()
print("stride metrics 400:",s4.round(3).to_dict()); print("stride metrics 800:",sm.round(3).to_dict())
eps=[]
for k in (1,2):
    for f in sorted(glob.glob(f"{EXP2}/res_long{k}/fold_*/fold_info.json")):
        j=json.load(open(f)); eps.append(j["diffusion"]["best_epoch"])
print("best epochs (800 run):",eps)
eps4=[json.load(open(f))["diffusion"]["best_epoch"] for f in sorted(glob.glob(f"{EXP2}/res_main/fold_*/fold_info.json"))]
print("best epochs (400 run):",eps4)
