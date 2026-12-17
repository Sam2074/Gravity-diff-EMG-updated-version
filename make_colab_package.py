"""Package the Experiment 2 strides for the GPU training scripts (GravDiff_Exp2_Data.zip)."""
import os, sys, json, shutil, tempfile
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import EXP2
tmp = tempfile.mkdtemp(); d = os.path.join(tmp, "GravDiff_Exp2_Data"); os.makedirs(d)
np.savez_compressed(os.path.join(d, "exp2_envelopes.npz"), X=np.load(os.path.join(EXP2, "exp2_X_raw.npy")).astype(np.float32))
for f in ("exp2_metadata.csv", "exp2_channels.json"):
    shutil.copy(os.path.join(EXP2, f), d)
out = shutil.make_archive(os.path.join(EXP2, "GravDiff_Exp2_Data"), "zip", tmp, "GravDiff_Exp2_Data")
print("wrote", out)
