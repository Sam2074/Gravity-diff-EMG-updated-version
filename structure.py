import numpy as np, pandas as pd, os
E=os.environ.get('GRAVDIFF_EXP1_DATA', os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data', 'GravDiff_Colab_Export'))
G=os.environ.get('GRAVDIFF_EXP1_RESULTS', os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results', 'exp1'))
rows=[]
for fd in sorted(d for d in os.listdir(E) if d.startswith('Fold')):
    sh=pd.read_csv(f'{E}/{fd}/tensor_shapes.csv').set_index('dataset')
    s=tuple(sh.loc['train',['n_intervals','n_channels','n_points']].astype(int))
    flat=np.load(f'{E}/{fd}/train_x.npy',allow_pickle=False)
    trF=flat.reshape(s,order='F'); trC=flat.reshape(s,order='C')
    st=tuple(sh.loc['test',['n_intervals','n_channels','n_points']].astype(int))
    te=np.load(f'{E}/{fd}/test_x.npy',allow_pickle=False).reshape(st,order='F')
    tm=pd.read_csv(f'{E}/{fd}/train_metadata.csv'); te_m=pd.read_csv(f'{E}/{fd}/test_metadata.csv')
    gen=np.load(f'{G}/{fd}/generated_mars_normalized.npy',allow_pickle=False); gs=np.load(f'{G}/{fd}/generated_mars_speed.npy',allow_pickle=False)
    for v in sorted(te_m.speed.unique()):
        sel=np.isclose(tm.speed.values,v)
        g=gen[np.isclose(gs,v)]; r=te[np.isclose(te_m.speed,v)]
        mF=trF[sel].mean(0); mC=trC[sel].mean(0); gm=g.mean(0); rm=r.mean(0)
        cF=np.corrcoef(gm.ravel(),mF.ravel())[0,1]; cC=np.corrcoef(gm.ravel(),mC.ravel())[0,1]
        # modulation depth: temporal SD of the mean profile, per channel, averaged
        depth=lambda m: m.std(axis=1).mean()
        # per-sample peak (max over time) averaged over samples and channels
        peak=lambda x: x.max(axis=2).mean()
        # per-sample temporal correlation with the population mean shape (phase consistency)
        def phase(x,ref):
            cs=[np.corrcoef(x[i,c],ref[c])[0,1] for i in range(len(x)) for c in range(x.shape[1])]
            return np.nanmean(cs)
        rows.append(dict(fold=fd[5:7],speed=v,corr_gen_vs_train_F=cF,corr_gen_vs_train_C=cC,
            depth_gen_mean=depth(gm),depth_real_mean=depth(rm),depth_train_mean=depth(mF),
            peak_gen=peak(g),peak_real=peak(r),peak_train=peak(trF[sel]),
            phase_gen=phase(g,mF),phase_real=phase(r,mF),phase_train=phase(trF[sel][:200],mF)))
R=pd.DataFrame(rows); print(R.round(3).to_string(index=False)); print(R.mean(numeric_only=True).round(3).to_string())
