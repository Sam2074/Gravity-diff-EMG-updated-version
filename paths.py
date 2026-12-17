"""Folder locations. Override with environment variables if your data or results live elsewhere."""
import os
ROOT = os.path.dirname(os.path.abspath(__file__))   # repository root (scripts sit at the top level)
RAW = os.environ.get("GRAVDIFF_RAW", os.path.join(ROOT, "data", "human_RAW_DATA.bin"))   # raw file of the L.O.O.P. dataset
EXP2 = os.environ.get("GRAVDIFF_EXP2", os.path.join(ROOT, "results", "exp2"))           # Experiment 2 intermediate files and results
FIGS = os.environ.get("GRAVDIFF_FIGS", os.path.join(ROOT, "results", "figures"))        # manuscript figures
os.makedirs(EXP2, exist_ok=True)
