import numpy as np, pandas as pd, os, json
from scipy.stats import wilcoxon
E=os.environ.get('GRAVDIFF_EXP1_DATA', os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data', 'GravDiff_Colab_Export'))
import sys; G=sys.argv[1]
folds=sorted(d for d in os.listdir(E) if d.startswith('Fold'))
def L(fd,k):
    sh=pd.read_csv(f'{E}/{fd}/tensor_shapes.csv').set_index('dataset')
    n={'train':'train','val':'validation','test':'test'}[k]
    s=tuple(sh.loc[n,['n_intervals','n_channels','n_points']].astype(int))
    x=np.load(f'{E}/{fd}/{k}_x.npy',allow_pickle=False).reshape(s,order='F')
    nm=pd.read_csv(f'{E}/{fd}/normalization.csv')
    return x,pd.read_csv(f'{E}/{fd}/{k}_metadata.csv'),nm.training_mean.values[None,:,None],nm.training_sd.values[None,:,None]
own={}; mars={}
for fd in folds:
    x,m,mu,sd=L(fd,'val'); own[m.participant.iloc[0]]=(x*sd+mu,m)
    x,m,mu,sd=L(fd,'test'); mars[m.participant.iloc[0]]=(x*sd+mu,m.speed.values)
mae=lambda a,b: float(np.mean(np.abs(a-b))); rmse=lambda a,b: float(np.sqrt(np.mean((a-b)**2)))
corr=lambda a,b: float(np.corrcoef(a.ravel(),b.ravel())[0,1])
chcorr=lambda a,b: float(np.mean([np.corrcoef(a[c],b[c])[0,1] for c in range(a.shape[0])]))
def phase(x,ref): return float(np.nanmean([np.corrcoef(x[i,c],ref[c])[0,1] for i in range(len(x)) for c in range(x.shape[1])]))
rows=[]; ex_strides={}
for fd in folds:
    tr,tm,mu,sd=L(fd,'train'); te,tem,_,_=L(fd,'test'); p=tem.participant.iloc[0]
    gen=np.load(f'{G}/{fd}/generated_mars_normalized.npy',allow_pickle=False); gs=np.load(f'{G}/{fd}/generated_mars_speed.npy',allow_pickle=False)
    xo,mo=own[p]; xo=(xo-mu)/sd
    for v in sorted(tem.speed.unique()):
        r=te[np.isclose(tem.speed.values,v)]; g=gen[np.isclose(gs,v)]
        sv=np.isclose(tm.speed.values,v)
        moon=tr[(tm.gravity=='0.17g').values&sv]; earth=tr[(tm.gravity=='1.00g').values&sv]
        rm=r.mean(0); gm=g.mean(0); mm=moon.mean(0); em=earth.mean(0)
        preds={'diffusion':gm,'linear':mm+0.253012*(em-mm),'moon':mm,'earth':em,
               'personal':(lambda a,b: a+0.253012*(b-a))(xo[(mo.gravity=='0.17g').values&np.isclose(mo.speed.values,v)].mean(0),xo[(mo.gravity=='1.00g').values&np.isclose(mo.speed.values,v)].mean(0)),
               'between':np.mean([((x[np.isclose(s,v)]-mu)/sd).mean(0) for q,(x,s) in mars.items() if q!=p and np.isclose(s,v).any()],axis=0)}
        row=dict(participant=p,speed=v,n=len(r))
        for k,pr in preds.items():
            row[f'{k}_mae']=mae(pr,rm); row[f'{k}_rmse']=rmse(pr,rm); row[f'{k}_r']=corr(pr,rm); row[f'{k}_chr']=chcorr(pr,rm)
        trs=tr[sv]; trmean=trs.mean(0)
        row.update(gen_sd=float(g.std(0).mean()), real_sd=float(r.std(0).mean()),
                   var_err=mae(g.std(0),r.std(0)),
                   pooled_sd=float((moon.std(0).mean()+earth.std(0).mean())/2),
                   depth_gen=float(gm.std(1).mean()), depth_real=float(rm.std(1).mean()), depth_train=float(trmean.std(1).mean()),
                   phase_gen=phase(g,trmean), phase_real=phase(r,trmean), phase_train=phase(trs,trmean))
        rows.append(row)
        if p=='L_13' and np.isclose(v,1.11): ex_strides=dict(real=r,gen=g,trmean=trmean)
R=pd.DataFrame(rows)
cols=[c for c in R.columns if c not in('participant','speed','n')]
P=R.groupby('participant').apply(lambda d: pd.Series({c:np.average(d[c],weights=d.n) for c in cols}),include_groups=False)
P['sd_ratio']=P.gen_sd/P.real_sd; P['sd_ratio_pooled']=P.gen_sd/P.pooled_sd
w=pd.read_csv(sys.argv[3]).set_index('participant')
P['wass']=w.activation_wasserstein
P['sd_ratio_reported']=w.generated_to_real_sd_ratio
P.to_csv(sys.argv[2])
out={}
summ=P.agg(['mean','std']).T
print(summ.round(3).to_string())
for m in ['mae','rmse','r']:
    a=P[f'diffusion_{m}']; b=P[f'linear_{m}']; t=wilcoxon(a,b); n=len(a)
    d=a-b; ranks=pd.Series(np.abs(d)).rank(); tp=ranks[d.values>0].sum(); tn=ranks[d.values<0].sum()
    sub=P.drop('L_05'); t2=wilcoxon(sub[f'diffusion_{m}'],sub[f'linear_{m}'])
    print(m,'diff mean %.3f'%d.mean(),'W',t.statistic,'p %.4f'%t.pvalue,'bonf %.4f'%min(1,3*t.pvalue),'rrb %.2f'%((tp-tn)/(tp+tn)),
          'wins(diffusion better)',int((d<0).sum() if m!='r' else (d>0).sum()),
          '| excl L_05 diff %.3f W %s p %.4f'%((sub[f"diffusion_{m}"]-sub[f"linear_{m}"]).mean(),t2.statistic,t2.pvalue))
print(P[['diffusion_mae','linear_mae','moon_mae','earth_mae','personal_mae','between_mae']].round(3).to_string())
np.savez(sys.argv[4],**ex_strides)
