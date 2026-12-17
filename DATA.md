# Data

The data are not redistributed here. Download version 2 of the L.O.O.P. dataset
(Santuz et al., 2026; doi:10.5281/zenodo.20508188; CC BY-NC 4.0) and place the
human raw-data file `human_RAW_DATA.RData`. Create a folder named `data` in the
repository's top folder. The reader (`rparse.py`) needs the file uncompressed, as

    data/human_RAW_DATA.bin

for example with

    gunzip -c human_RAW_DATA.RData > data/human_RAW_DATA.bin

or, on any system,

    python -c "import gzip, shutil; shutil.copyfileobj(gzip.open('human_RAW_DATA.RData'), open('data/human_RAW_DATA.bin', 'wb'))"

You can also point the `GRAVDIFF_RAW` environment variable to the file.

Experiment 1 uses the preprocessed walking export `GravDiff_Colab_Export`. Build it with

    python gravdiff_preprocessing.py

which writes `data/GravDiff_Colab_Export/` (or set `GRAVDIFF_EXP1_DATA` to another location).
