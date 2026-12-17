import os
import sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from paths import EXP2, RAW
from exp2_common import *
X,M,ch=load(); S=build_sets(X,M,ch)
sids=sorted(S); parts=sorted({S[s]["participant"] for s in sids})
print(len(sids),"sets",len(parts),"participants; masked channel-sets:",sum((~S[s]["mask"]).sum() for s in sids))
mean=lambda a:a.mean(0)
rows=[]
for p in parts:
    test=[s for s in sids if S[s]["participant"]==p]
    train=[s for s in sids if S[s]["participant"]!=p]
    for s in test:
        d=S[s]; E,Mo,Ma=mean(d["E"]),mean(d["Mo"]),mean(d["Ma"]); mk=d["mask"]
        same=[t for t in train if S[t]["gait"]==d["gait"]]
        preds={}
        preds["Moon-only"]=Mo; preds["Earth-only"]=E
        lin=Mo+W_LIN*(E-Mo); preds["Linear (w=0.253)"]=lin
        # learned scalar w per gait (training participants, masked channels ignored)
        num=den=0
        for t in same:
            dt=S[t]; m=dt["mask"]; a=mean(dt["E"])-mean(dt["Mo"]); b=mean(dt["Ma"])-mean(dt["Mo"])
            num+=np.sum(a[m]*b[m]); den+=np.sum(a[m]**2)
        w=num/den; preds["Linear, learned w"]=Mo+w*(E-Mo)
        # population residual correction (same gait)
        res=np.zeros_like(E); cnt=np.zeros(E.shape[0])
        for t in same:
            dt=S[t]; m=dt["mask"]; r=mean(dt["Ma"])-(mean(dt["Mo"])+W_LIN*(mean(dt["E"])-mean(dt["Mo"])))
            res[m]+=r[m]; cnt[m]+=1
        res=res/np.maximum(cnt,1)[:,None]
        preds["Linear + mean residual"]=lin+res
        # residual correction using learned w
        res2=np.zeros_like(E); 
        for t in same:
            dt=S[t]; m=dt["mask"]; r=mean(dt["Ma"])-(mean(dt["Mo"])+w*(mean(dt["E"])-mean(dt["Mo"])))
            res2[m]+=r[m]
        res2=res2/np.maximum(cnt,1)[:,None]
        preds["Learned w + mean residual"]=Mo+w*(E-Mo)+res2
        # oracle w (uses test Mars; upper bound for linear)
        a=E-Mo; b=Ma-Mo; wo=np.sum(a[mk]*b[mk])/np.sum(a[mk]**2); preds["Oracle w (not a baseline)"]=Mo+wo*(E-Mo)
        for k,v in preds.items():
            rows.append(dict(participant=p,set_id=s,gait=d["gait"],method=k,w=(w if "learned" in k else np.nan),**profile_metrics(v,Ma,mk)))
        # noise ceiling: split-half
        A=d["Ma"][0::2].mean(0); B=d["Ma"][1::2].mean(0)
        rows.append(dict(participant=p,set_id=s,gait=d["gait"],method="Noise ceiling (split-half/2)",MAE=np.mean(np.abs(A-B)[mk])/2,RMSE=np.sqrt(np.mean(((A-B)[mk])**2))/2))
R=pd.DataFrame(rows)
R.to_csv(f"{EXP2}/baselines_by_set.csv",index=False)
order=["Noise ceiling (split-half/2)","Moon-only","Earth-only","Linear (w=0.253)","Linear, learned w","Linear + mean residual","Learned w + mean residual","Oracle w (not a baseline)"]
P=R.groupby(["method","participant"])[["MAE","RMSE","r_vec","r_ch"]].mean().groupby("method").mean().loc[order]
print(P.round(3))
print("\nby gait (MAE):"); print(R.groupby(["method","gait"]).MAE.mean().unstack().loc[order].round(3))
print("\nlearned w by gait:", R[R.method=="Linear, learned w"].groupby("gait").w.mean().round(3).to_dict())
