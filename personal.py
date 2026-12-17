import numpy as np, pandas as pd, os
E=os.environ.get('GRAVDIFF_EXP1_DATA', os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data', 'GravDiff_Colab_Export'))
folds=sorted(d for d in os.listdir(E) if d.startswith('Fold'))
def L(fd,k):
    sh=pd.read_csv(f'{E}/{fd}/tensor_shapes.csv').set_index('dataset')
    n={'train':'train','val':'validation','test':'test'}[k]
    s=tuple(sh.loc[n,['n_intervals','n_channels','n_points']].astype(int))
    x=np.load(f'{E}/{fd}/{k}_x.npy',allow_pickle=False).reshape(s,order='F')
    nm=pd.read_csv(f'{E}/{fd}/normalization.csv'); mu=nm.training_mean.values[None,:,None]; sd=nm.training_sd.values[None,:,None]
    return x, pd.read_csv(f'{E}/{fd}/{k}_metadata.csv'), mu, sd
# collect every participant's own Earth/Moon in ORIGINAL scale (from the fold where they are validation)
own={}
for fd in folds:
    x,m,mu,sd=L(fd,'val'); p=m.participant.iloc[0]; own[p]=(x*sd+mu, m)
rows=[]
for fd in folds:
    te,tm,mu,sd=L(fd,'test'); p=tm.participant.iloc[0]
    xo,mo=own[p]; xo=(xo-mu)/sd   # re-normalise with THIS fold's training stats
    tr,trm,_,_=L(fd,'train')
    for v in sorted(tm.speed.unique()):
        r=te[np.isclose(tm.speed.values,v)].mean(0)
        moon=xo[(mo.gravity=='0.17g').values & np.isclose(mo.speed.values,v)].mean(0)
        earth=xo[(mo.gravity=='1.00g').values & np.isclose(mo.speed.values,v)].mean(0)
        plin=moon+0.253012*(earth-moon)
        pm=tr[(trm.gravity=='0.17g').values & np.isclose(trm.speed.values,v)].mean(0); pe=tr[(trm.gravity=='1.00g').values & np.isclose(trm.speed.values,v)].mean(0)
        poplin=pm+0.253012*(pe-pm)
        rows.append(dict(participant=p,speed=v,n=int(np.isclose(tm.speed.values,v).sum()),
            personal_linear_mae=np.abs(plin-r).mean(),personal_moon_mae=np.abs(moon-r).mean(),personal_earth_mae=np.abs(earth-r).mean(),
            population_linear_mae=np.abs(poplin-r).mean(),
            personal_linear_corr=np.corrcoef(plin.ravel(),r.ravel())[0,1]))
R=pd.DataFrame(rows)
P=R.groupby('participant').apply(lambda g: pd.Series({c:np.average(g[c],weights=g.n) for c in R.columns if c not in('participant','speed','n')}),include_groups=False)
print(P.round(3).to_string()); print('\nmean over participants'); print(P.mean().round(3).to_string())
