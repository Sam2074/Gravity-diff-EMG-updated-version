import os
import sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from paths import EXP2, RAW
from exp2_common import *
from scipy.stats import wilcoxon
X,M,ch=load(); S=build_sets(X,M,ch)
MUS=["VL","ST","BF","TA","GM","SO"]
def bh(p):
    p=np.asarray(p); n=len(p); o=np.argsort(p); q=np.empty(n); run=1
    for r,i in list(enumerate(o))[::-1]:
        run=min(run,p[i]*n/(r+1)); q[i]=run
    return q
def boot(x,B=10000,seed=1):
    r=np.random.default_rng(seed); x=np.asarray(x); return np.percentile([np.median(x[r.integers(0,len(x),len(x))]) for _ in range(B)],[2.5,97.5])
GN={"W":"Walking","S":"Skipping","R":"Running"}
# ---------- (1) stride duration ----------
dur=M.groupby(["set_id","participant","gait","speed","gravity"]).duration_s.mean().unstack()
dur["lin"]=dur[0.17]+W_LIN*(dur[1.0]-dur[0.17]); dur["dev_ms"]=1000*(dur[0.38]-dur["lin"])
dur["span_ms"]=1000*(dur[1.0]-dur[0.17]); dur["w"]=(dur[0.38]-dur[0.17])/(dur[1.0]-dur[0.17])
dur=dur.reset_index()
print("STRIDE DURATION (participant-level; deviation of Mars from gravity-linear prediction)")
drows=[]
for g in ["W","S","R"]:
    pp=dur[dur.gait==g].groupby("participant")[[1.0,0.38,0.17,"lin","dev_ms","span_ms","w"]].mean()
    st=wilcoxon(pp.dev_ms,method="exact")
    lo,hi=boot(pp.w)
    drows.append(dict(gait=GN[g],n=len(pp),earth_s=pp[1.0].mean(),mars_s=pp[0.38].mean(),moon_s=pp[0.17].mean(),
                      dev_ms_median=pp.dev_ms.median(),n_positive=int((pp.dev_ms>0).sum()),p=st.pvalue,
                      w_median=pp.w.median(),w_ci=f"{lo:.2f}-{hi:.2f}",span_ms=pp.span_ms.median()))
D=pd.DataFrame(drows); print(D.round(3).to_string(index=False)); D.to_csv(f"{EXP2}/physio_duration.csv",index=False)
# ---------- (2) activation amplitude & profile effective weight per gait x muscle-role ----------
rows=[]
for s,d in S.items():
    E,Mo,Ma=[d[k].mean(0) for k in ["E","Mo","Ma"]]
    for j,c in enumerate(ch):
        if not d["mask"][j]: continue
        aE,aMo,aMa=E[j].mean(),Mo[j].mean(),Ma[j].mean()
        dif=E[j]-Mo[j]
        w_prof=np.sum(dif*(Ma[j]-Mo[j]))/np.sum(dif**2)
        rows.append(dict(set_id=s,participant=d["participant"],gait=d["gait"],channel=c,role=c.split("_")[0],muscle=c.split("_")[1],
                         amp_E=aE,amp_Mo=aMo,amp_Ma=aMa,amp_dev=aMa-(aMo+W_LIN*(aE-aMo)),amp_span=aE-aMo,
                         w_amp=(aMa-aMo)/(aE-aMo) if abs(aE-aMo)>0.1 else np.nan, w_prof=w_prof,
                         r_Ma_E=np.corrcoef(Ma[j],E[j])[0,1], r_Ma_Mo=np.corrcoef(Ma[j],Mo[j])[0,1]))
A=pd.DataFrame(rows); A.to_csv(f"{EXP2}/physio_channels_by_set.csv",index=False)
# participant-level per gait x channel
out=[]
for (g,c),grp in A.groupby(["gait","channel"]):
    pp=grp.groupby("participant")[["amp_dev","w_prof","r_Ma_E","r_Ma_Mo"]].mean()
    if len(pp)<5: continue
    p_amp=wilcoxon(pp.amp_dev,method="exact").pvalue
    p_prof=wilcoxon(pp.w_prof-W_LIN,method="exact").pvalue
    p_shape=wilcoxon(pp.r_Ma_E-pp.r_Ma_Mo,method="exact").pvalue
    out.append(dict(gait=GN[g],channel=c,n=len(pp),amp_dev_median=pp.amp_dev.median(),p_amp=p_amp,
                    w_prof_median=pp.w_prof.median(),p_wprof=p_prof,
                    shape_Earth_minus_Moon=np.median(pp.r_Ma_E-pp.r_Ma_Mo),p_shape=p_shape))
T=pd.DataFrame(out)
for col in ["p_amp","p_wprof","p_shape"]: T["q"+col[1:]]=bh(T[col].values)
T.to_csv(f"{EXP2}/physio_gait_muscle.csv",index=False)
pd.set_option("display.width",220)
print("\nPER GAIT x MUSCLE (participant-level medians; q = BH-FDR over 36 tests each)")
print(T[["gait","channel","n","amp_dev_median","q_amp","w_prof_median","q_wprof","shape_Earth_minus_Moon","q_shape"]].round(3).to_string(index=False))
# gait-level summary: median over channels within participant, then across participants
print("\nGAIT-LEVEL: profile weight (0.253 = gravity-linear; 0 = Moon-like; 1 = Earth-like)")
gl=[]
for g in ["W","S","R"]:
    pp=A[A.gait==g].groupby("participant")[["w_prof","amp_dev"]].median()
    lo,hi=boot(pp.w_prof)
    gl.append(dict(gait=GN[g],n=len(pp),w_prof_median=pp.w_prof.median(),ci=f"{lo:.2f}-{hi:.2f}",n_above_linear=int((pp.w_prof>W_LIN).sum()),
                   p=wilcoxon(pp.w_prof-W_LIN,method="exact").pvalue,amp_dev_median=pp.amp_dev.median(),
                   p_amp=wilcoxon(pp.amp_dev,method="exact").pvalue))
G=pd.DataFrame(gl); print(G.round(3).to_string(index=False)); G.to_csv(f"{EXP2}/physio_gait_level.csv",index=False)
