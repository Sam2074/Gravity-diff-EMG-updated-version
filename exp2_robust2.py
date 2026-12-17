import os
import sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from paths import EXP2, RAW
from exp2_common import *
from scipy.stats import wilcoxon
X,M,ch=load(); S=build_sets(X,M,ch)
R=pd.read_csv(f"{EXP2}/exp2_all_results_by_set.csv")
D="Diffusion (mean of samples)"
comps=["Ridge (nested CV)","Diffusion, no own Earth/Moon","Deterministic U-Net","Population mean (no own shape)","Linear interpolation"]
tend2=set(M[M.rec_type=="TEND2"].set_id); masked={s for s,d in S.items() if (~d["mask"]).any()}
def summarize(sel,label):
    Rs=R[R.set_id.isin(sel)]
    P=Rs.groupby(["method","participant"]).MAE.mean().unstack(0)
    line=[f"{label}: {len(sel)} sets, {P.shape[0]} participants | diffusion {P[D].mean():.3f}"]
    for m in comps:
        d=P[D]-P[m]; p=wilcoxon(P[D],P[m],method="exact").pvalue if len(d)>=5 else np.nan
        line.append(f"   vs {m:32s} {P[m].mean():.3f}  diff {d.mean():+.3f}  wins {int((d<0).sum())}/{len(d)}  p={p:.3f}")
    print("\n".join(line))
allsets=set(R.set_id)
summarize(allsets,"ALL")
summarize(allsets-tend2,"TEND-only (no TEND2 recordings)")
summarize(allsets-masked,"No masked channels")
# hierarchical bootstrap of set-level differences (participants, then sets within)
print("\nHierarchical bootstrap (participants, then sets): mean set-level difference, 95% CI")
rng=np.random.default_rng(3)
piv=R.pivot_table(index=["participant","set_id"],columns="method",values="MAE")
parts=piv.index.get_level_values(0).unique()
for m in comps:
    d=(piv[D]-piv[m]); grp={p:d.loc[p].values for p in parts}; bs=[]
    for _ in range(10000):
        ps=rng.choice(parts,len(parts)); v=np.concatenate([rng.choice(grp[p],len(grp[p])) for p in ps]); bs.append(v.mean())
    print(f"   diffusion - {m:32s} {d.mean():+.3f}  [{np.percentile(bs,2.5):+.3f}, {np.percentile(bs,97.5):+.3f}]")
print("\nTEND2 sets:",sorted(tend2)); print("masked sets:",len(masked))
