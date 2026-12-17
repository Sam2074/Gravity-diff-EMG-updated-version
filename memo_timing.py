import numpy as np, pandas as pd, os, sys
E=os.environ.get('GRAVDIFF_EXP1_DATA', os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data', 'GravDiff_Colab_Export')); G=sys.argv[1]
folds=sorted(d for d in os.listdir(E) if d.startswith('Fold'))
def L(fd,k):
    sh=pd.read_csv(f'{E}/{fd}/tensor_shapes.csv').set_index('dataset'); n={'train':'train','test':'test'}[k]
    s=tuple(sh.loc[n,['n_intervals','n_channels','n_points']].astype(int))
    return np.load(f'{E}/{fd}/{k}_x.npy',allow_pickle=False).reshape(s,order='F'), pd.read_csv(f'{E}/{fd}/{k}_metadata.csv')
def nn_dist(A,B):  # RMS distance from each row of A to nearest row of B
    a=A.reshape(len(A),-1); b=B.reshape(len(B),-1)
    d2=(a**2).sum(1)[:,None]+(b**2).sum(1)[None,:]-2*a@b.T
    return np.sqrt(np.maximum(d2,0).min(1)/a.shape[1])
rows=[]; tim=[]
ch=pd.read_csv(f'{E}/Fold_01_Test_L_03/channel_order.csv').channel.tolist()
for fd in folds:
    tr,tm=L(fd,'train'); te,tem=L(fd,'test'); p=tem.participant.iloc[0]
    gen=np.load(f'{G}/{fd}/generated_mars_normalized.npy',allow_pickle=False)
    dg=nn_dist(gen,tr); dr=nn_dist(te,tr)
    # train-to-train nearest neighbour from a DIFFERENT participant (how close strides of different people get)
    rows.append(dict(participant=p,gen_med=np.median(dg),real_med=np.median(dr),gen_min=dg.min(),real_min=dr.min(),
                     frac_gen_below_real_min=float((dg<dr.min()).mean()),frac_gen_below_real_p5=float((dg<np.percentile(dr,5)).mean())))
    gs=np.load(f'{G}/{fd}/generated_mars_speed.npy',allow_pickle=False)
    for ci in range(11):
        tim.append(dict(participant=p,channel=ch[ci],real_sd=np.std(np.argmax(te[:,ci],1)/2.55),gen_sd=np.std(np.argmax(gen[:,ci],1)/2.55)))
R=pd.DataFrame(rows).set_index('participant'); print(R.round(3).to_string()); print(R.mean().round(3).to_string())
T=pd.DataFrame(tim).groupby('channel')[['real_sd','gen_sd']].mean(); print(T.round(1).to_string()); print('overall',T.mean().round(1).to_dict())
R.to_csv(sys.argv[2]); T.to_csv(sys.argv[3])
