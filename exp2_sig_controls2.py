import os
import sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from paths import EXP2, RAW
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "exp2_sig_controls.py")).read().split("rows=[]")[0])
# ---- cross-gait reference at the SAME gravity (walking <-> running, both lead-left): same people, same session, same electrodes ----
W=pick_sets("W"); Rn=pick_sets("R"); common=sorted(set(W)&set(Rn)); n=len(common)
print("people with walking and running sets:",common)
out=[]
for kind in ["gain","shape"]:
    for g_tr,g_te,lev_tr,lev_te,label in [
        (W,Rn,"E","E","Walking -> Running (Earth)"),(Rn,W,"E","E","Running -> Walking (Earth)"),
        (W,Rn,"Ma","Ma","Walking -> Running (Mars)"),
        (W,W,"E","Ma","Walking: Earth -> Mars"),(W,W,"Mo","Ma","Walking: Moon -> Mars"),(W,W,"E","Mo","Walking: Earth -> Moon"),
        (Rn,Rn,"E","Ma","Running: Earth -> Mars"),(Rn,Rn,"Mo","Ma","Running: Moon -> Mars"),(Rn,Rn,"E","Mo","Running: Earth -> Moon")]:
        Xtr,ytr=build(g_tr,common,lev_tr,kind); Xte,yte=build(g_te,common,lev_te,kind)
        accs=[]
        for cname,cf in CLF.items():
            a=per_person_acc(cf().fit(Xtr,ytr),Xte,yte,n); accs.append(a.mean())
        out.append(dict(features=kind,comparison=label,n=n,chance=round(1/n,3),LinearSVM=accs[0],Logistic=accs[1],NearestCentroid=accs[2]))
C=pd.DataFrame(out); print(C.round(2).to_string(index=False)); C.to_csv(f"{EXP2}/signature_crossgait.csv",index=False)
# ---- permutation test (main scenario: Earth+Moon -> Mars, gain features, LinearSVM): participant labels shuffled in training ----
print("\nPermutation tests (200 shuffles of training identities):")
for g in ["W","S","R"]:
    sets=pick_sets(g); parts=sorted(sets); n=len(parts)
    E=build(sets,parts,"E","gain"); Mo=build(sets,parts,"Mo","gain"); Ma=build(sets,parts,"Ma","gain")
    Xtr=np.vstack([E[0],Mo[0]]); ytr=np.concatenate([E[1],Mo[1]])
    obs=per_person_acc(CLF["LinearSVM"]().fit(Xtr,ytr),*Ma,n).mean()
    r=np.random.default_rng(7); null=[]
    for _ in range(200):
        perm=r.permutation(n)            # relabel whole participants (keeps stride grouping)
        null.append(per_person_acc(CLF["LinearSVM"]().fit(Xtr,perm[ytr]),*Ma,n).mean())
    null=np.array(null); p=(1+np.sum(null>=obs))/(1+len(null))
    print(f"  {GN[g]:9s} observed {obs:.3f}  null mean {null.mean():.3f}  null 99th pct {np.percentile(null,99):.3f}  p = {p:.4f}")
