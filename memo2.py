import numpy as np, pandas as pd, os, sys
E=os.environ.get('GRAVDIFF_EXP1_DATA', os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data', 'GravDiff_Colab_Export')); G=sys.argv[1]
folds=sorted(d for d in os.listdir(E) if d.startswith('Fold'))
def L(fd,k):
    sh=pd.read_csv(f'{E}/{fd}/tensor_shapes.csv').set_index('dataset'); n={'train':'train','test':'test'}[k]
    s=tuple(sh.loc[n,['n_intervals','n_channels','n_points']].astype(int))
    return np.load(f'{E}/{fd}/{k}_x.npy',allow_pickle=False).reshape(s,order='F'), pd.read_csv(f'{E}/{fd}/{k}_metadata.csv')
def dmat(A,B):
    a=A.reshape(len(A),-1); b=B.reshape(len(B),-1)
    return np.sqrt(np.maximum((a**2).sum(1)[:,None]+(b**2).sum(1)[None,:]-2*a@b.T,0)/a.shape[1])
rows=[]
for fd in folds:
    tr,tm=L(fd,'train'); te,tem=L(fd,'test'); p=tem.participant.iloc[0]
    gen=np.load(f'{G}/{fd}/generated_mars_normalized.npy',allow_pickle=False)
    dg=dmat(gen,tr).min(1)
    # within-condition nearest neighbour among training strides (same participant, gravity, speed; excluding itself)
    D=dmat(tr,tr); np.fill_diagonal(D,np.inf)
    key=np.array((tm.participant+'_'+tm.gravity.astype(str)+'_'+tm.speed.astype(str)).tolist(),dtype=object)
    same=key[:,None]==key[None,:]
    wc=np.where(same,D,np.inf).min(1)
    rows.append(dict(participant=p,gen_nn_median=np.median(dg),gen_nn_min=dg.min(),within_cond_nn_median=np.median(wc),within_cond_nn_p5=np.percentile(wc,5),
                     frac_gen_below_within_median=float((dg<np.median(wc)).mean()),frac_gen_below_within_p5=float((dg<np.percentile(wc,5)).mean())))
R=pd.DataFrame(rows).set_index('participant'); print(R.round(3).to_string()); print(R.mean().round(3).to_string()); R.to_csv(sys.argv[2])
