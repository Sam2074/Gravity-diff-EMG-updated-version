import os
import sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from paths import EXP2, RAW
from rparse import *
import numpy as np, pandas as pd
obj, r = read_rdata(RAW)
D = obj[0][1]; names = D.names()
rows=[]
for nm, rec in zip(names, D.items):
    emg=rec["emg"]; cn=emg.names()[1:]
    swapped = cn[0].startswith("TRAIL")
    for c in cn:
        x=np.asarray(emg[c].data,float)
        mx=np.max(np.abs(x))
        rail=np.sum(np.abs(x)>=4.999)
        rows.append(dict(rec=nm, ch=c, swapped=swapped, maxabs=mx, rail=rail, rail_frac=rail/len(x)))
df=pd.DataFrame(rows)
print(df[df.rail>0].sort_values("rail",ascending=False).to_string())
print("swapped recs:", sorted(df[df.swapped].rec.unique()))
df.to_csv(f"{EXP2}/saturation_all.csv",index=False)
