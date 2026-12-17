# ================================================================
# GRAVDIFF-EMG — RERUN WITH FIXED NOISE SCHEDULE (T = 1000)
# Runs, in order, the cells of the original notebook:
#   1. COLAB STEP 1 — SAFE EXTRACT + VERIFY FOLD 01
#   2. FINAL LOSO EXPERIMENT — ALL 8 FOLDS (only change: DIFFUSION_STEPS = 1000)
#   3. HELD-OUT MARS EVALUATION — PHASE 1
#   4. HELD-OUT MARS EVALUATION — PHASE 2
#   5. FINAL RESULTS + VISUALIZATION PACKAGE
#   6. CREATE MASTER BACKUP
# Usage in a Colab code cell:   %run /content/gravdiff_rerun_T1000_v2.py
# Needs /content/GravDiff_Colab_Export.zip and a GPU runtime.
# If Colab disconnects, run the same line again in the SAME runtime:
# finished folds are skipped automatically.
# ================================================================
import os, sys
try:
    import torch
    if not torch.cuda.is_available():
        raise SystemExit("STOP: no GPU. Runtime -> Change runtime type -> T4 GPU, then run again.")
    print("GPU:", torch.cuda.get_device_name(0))
except ImportError:
    raise SystemExit("STOP: PyTorch not found in this runtime.")
# ---------------------------------------------------------------
# Locate the data zip: exact name, a renamed copy such as
# "GravDiff_Colab_Export (1).zip", or one inside a subfolder.
# If none is found, show an upload button in this cell's output.
# ---------------------------------------------------------------
import glob, shutil
ZIP_TARGET = "/content/GravDiff_Colab_Export.zip"
def _find_zip():
    hits = sorted(glob.glob("/content/**/GravDiff_Colab_Export*.zip", recursive=True),
                  key=os.path.getmtime, reverse=True)
    return hits[0] if hits else None
if not os.path.exists(ZIP_TARGET):
    found = _find_zip()
    if found is None:
        print("GravDiff_Colab_Export.zip not found in /content.")
        print("Click 'Choose Files' below and select GravDiff_Colab_Export.zip from your computer.")
        from google.colab import files as _files
        _files.upload()
        found = _find_zip()
    if found is None:
        raise SystemExit("STOP: GravDiff_Colab_Export.zip still not found. Upload it, then run this cell again.")
    if found != ZIP_TARGET:
        print("Using", found, "->", ZIP_TARGET)
        shutil.copy(found, ZIP_TARGET)
print("Data zip:", ZIP_TARGET, round(os.path.getsize(ZIP_TARGET) / 1024**2, 1), "MB")


# ######################################################################
print('\n' + '='*70 + '\nSTEP 1/6: EXTRACT DATA\n' + '='*70)
# ######################################################################
# ================================================================
# GRAVDIFF-EMG
# COLAB STEP 1 — SAFE EXTRACT + VERIFY FOLD 01
# ================================================================

import os
import zipfile
import numpy as np
import pandas as pd

ZIP_PATH = "/content/GravDiff_Colab_Export.zip"
ROOT = "/content/GravDiff_Colab_Export"


# ================================================================
# 1. VERIFY ZIP
# ================================================================

print("ZIP exists:", os.path.exists(ZIP_PATH))

assert os.path.exists(ZIP_PATH), \
    "GravDiff_Colab_Export.zip was not found in /content/"


zip_size_mb = os.path.getsize(ZIP_PATH) / (1024 ** 2)

print("ZIP size:", round(zip_size_mb, 2), "MB")

print("Valid ZIP:", zipfile.is_zipfile(ZIP_PATH))


assert zipfile.is_zipfile(ZIP_PATH), (
    "The uploaded file is not a valid ZIP. "
    "Delete it from Colab and upload GravDiff_Colab_Export.zip again."
)


# ================================================================
# 2. EXTRACT
# ================================================================

if not os.path.exists(ROOT):

    with zipfile.ZipFile(ZIP_PATH, "r") as z:

        print("Files inside ZIP:", len(z.namelist()))

        z.extractall("/content")


print("Extracted folder exists:", os.path.exists(ROOT))

assert os.path.exists(ROOT), \
    "Extraction failed."


# ================================================================
# 3. SELECT FOLD 01
# ================================================================

folder = os.path.join(
    ROOT,
    "Fold_01_Test_L_03"
)


print("\nFold folder:")
print(folder)


assert os.path.exists(folder), \
    "Fold_01_Test_L_03 folder not found."


# ================================================================
# 4. LOAD SHAPE INFORMATION
# ================================================================

shapes = pd.read_csv(
    os.path.join(
        folder,
        "tensor_shapes.csv"
    )
)


print("\nSaved tensor shapes:")
print(shapes)


def get_shape(dataset_name):

    row = shapes.loc[
        shapes["dataset"] == dataset_name,
        [
            "n_intervals",
            "n_channels",
            "n_points"
        ]
    ].iloc[0]

    return tuple(
        row.astype(int)
    )


train_shape = get_shape("train")
val_shape = get_shape("validation")
test_shape = get_shape("test")


# ================================================================
# 5. LOAD EMG ARRAYS
#
# order="F" is REQUIRED because arrays came from R.
# ================================================================

train_x = np.load(
    os.path.join(
        folder,
        "train_x.npy"
    )
).reshape(
    train_shape,
    order="F"
)


val_x = np.load(
    os.path.join(
        folder,
        "val_x.npy"
    )
).reshape(
    val_shape,
    order="F"
)


test_x = np.load(
    os.path.join(
        folder,
        "test_x.npy"
    )
).reshape(
    test_shape,
    order="F"
)


# ================================================================
# 6. LOAD GRAVITY LABELS
# ================================================================

train_g = np.load(
    os.path.join(
        folder,
        "train_gravity.npy"
    )
)


val_g = np.load(
    os.path.join(
        folder,
        "val_gravity.npy"
    )
)


test_g = np.load(
    os.path.join(
        folder,
        "test_gravity.npy"
    )
)


# ================================================================
# 7. LOAD METADATA
# ================================================================

train_meta = pd.read_csv(
    os.path.join(
        folder,
        "train_metadata.csv"
    )
)


val_meta = pd.read_csv(
    os.path.join(
        folder,
        "val_metadata.csv"
    )
)


test_meta = pd.read_csv(
    os.path.join(
        folder,
        "test_metadata.csv"
    )
)


# ================================================================
# 8. DISPLAY MAIN RESULTS
# ================================================================

print("\n========================================")
print("FOLD 01 DATA CHECK")
print("========================================")


print("\nTrain shape:")
print(train_x.shape)


print("\nValidation shape:")
print(val_x.shape)


print("\nTest shape:")
print(test_x.shape)


print("\nTrain gravity counts:")
print(
    np.unique(
        train_g,
        return_counts=True
    )
)


print("\nValidation gravity counts:")
print(
    np.unique(
        val_g,
        return_counts=True
    )
)


print("\nTest gravity counts:")
print(
    np.unique(
        test_g,
        return_counts=True
    )
)


# ================================================================
# 9. FINITE CHECK
# ================================================================

print("\nTrain finite:")
print(np.isfinite(train_x).all())


print("\nValidation finite:")
print(np.isfinite(val_x).all())


print("\nTest finite:")
print(np.isfinite(test_x).all())


# ================================================================
# 10. TRAINING NORMALIZATION CHECK
# ================================================================

train_means = train_x.mean(
    axis=(0, 2)
)


train_sds = train_x.std(
    axis=(0, 2),
    ddof=1
)


print("\nTraining channel means:")
print(train_means)


print("\nTraining channel SDs:")
print(train_sds)


# ================================================================
# 11. HARD SAFETY CHECKS
# ================================================================

assert train_x.shape == (762, 11, 256)
assert val_x.shape == (104, 11, 256)
assert test_x.shape == (104, 11, 256)


assert set(
    np.round(
        np.unique(train_g),
        2
    )
) == {0.17, 1.00}


assert set(
    np.round(
        np.unique(val_g),
        2
    )
) == {0.17, 1.00}


assert set(
    np.round(
        np.unique(test_g),
        2
    )
) == {0.38}


assert np.isfinite(train_x).all()
assert np.isfinite(val_x).all()
assert np.isfinite(test_x).all()


assert len(train_meta) == 762
assert len(val_meta) == 104
assert len(test_meta) == 104


print("\n========================================")
print("COLAB DATA LOAD CHECK PASSED")
print("========================================")


# ######################################################################
print('\n' + '='*70 + '\nSTEP 2/6: TRAIN ALL 8 FOLDS (T = 1000)\n' + '='*70)
# ######################################################################
# ================================================================
# GRAVDIFF-EMG
# FINAL LOSO EXPERIMENT
# ALL 8 FOLDS — GRAVITY + SPEED CONDITIONAL 1D DDPM
#
# TRAIN:
#   Earth 1.00g + Moon 0.17g only
#
# VALIDATION:
#   Earth 1.00g + Moon 0.17g only
#
# GENERATION:
#   unseen Mars-like gravity = 0.38g
#
# CONDITIONING:
#   gravity + walking speed
#
# IMPORTANT:
#   Real Mars EMG test_x.npy is NEVER loaded in this script.
#   Mars metadata are used only to obtain:
#       - number of generated samples
#       - walking-speed condition
#
#   No Mars EMG is used for:
#       - training
#       - validation
#       - early stopping
#       - hyperparameter selection
#
#   The script saves each fold immediately.
#   If interrupted, rerunning will skip completed folds.
# ================================================================


# ================================================================
# 1. IMPORTS
# ================================================================

import os
import gc
import math
import json
import random
import shutil

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.data import TensorDataset, DataLoader


# ================================================================
# 2. GLOBAL CONFIGURATION — FROZEN
# ================================================================

BASE_SEED = 2026

N_CHANNELS = 11
SIGNAL_LENGTH = 256

BASE_CHANNELS = 64
COND_DIM = 128

DIFFUSION_STEPS = 1000   # FIX: was 200; 1e-4 -> 0.02 schedule needs T = 1000 to reach pure noise

BATCH_SIZE = 32

LEARNING_RATE = 2e-4
WEIGHT_DECAY = 1e-4

MAX_EPOCHS = 400
PATIENCE = 40

BETA_START = 1e-4
BETA_END = 0.02

MOON_GRAVITY = 0.17
MARS_GRAVITY = 0.38
EARTH_GRAVITY = 1.00

MIN_SPEED = 1.11
MAX_SPEED = 1.39

VALID_SPEEDS = np.array(
    [1.11, 1.39],
    dtype=np.float32
)

ROOT = "/content/GravDiff_Colab_Export"

OUTPUT_ROOT = (
    "/content/"
    "GravDiff_All8_GravitySpeed"
)

RESUME_COMPLETED_FOLDS = True


EXPECTED_FOLDS = [
    "Fold_01_Test_L_03",
    "Fold_02_Test_L_05",
    "Fold_03_Test_L_06",
    "Fold_04_Test_L_07",
    "Fold_05_Test_L_08",
    "Fold_06_Test_L_10",
    "Fold_07_Test_L_11",
    "Fold_08_Test_L_13"
]


# ================================================================
# 3. DEVICE
# ================================================================

device = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

print("Device:", device)

if device.type == "cuda":

    print(
        "GPU:",
        torch.cuda.get_device_name(0)
    )

else:

    raise RuntimeError(
        "GPU not detected. "
        "Select Runtime > Change runtime type > T4 GPU."
    )


# ================================================================
# 4. VERIFY EXPORT ROOT
# ================================================================

assert os.path.exists(ROOT), (
    f"{ROOT} was not found. "
    "Extract GravDiff_Colab_Export.zip first."
)

os.makedirs(
    OUTPUT_ROOT,
    exist_ok=True
)


for fold_name in EXPECTED_FOLDS:

    fold_path = os.path.join(
        ROOT,
        fold_name
    )

    assert os.path.exists(fold_path), (
        f"Missing fold folder: {fold_name}"
    )


print("\nAll 8 export folders found.")


# ================================================================
# 5. REPRODUCIBILITY FUNCTION
# ================================================================

def set_seed(seed):

    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ================================================================
# 6. SAFE FLOAT HELPERS
# ================================================================

def values_match_allowed(
    values,
    allowed_values,
    atol=1e-5
):

    values = np.asarray(values)

    allowed_values = np.asarray(
        allowed_values
    )

    for value in np.unique(values):

        if not np.any(
            np.isclose(
                value,
                allowed_values,
                atol=atol
            )
        ):

            return False

    return True


def speeds_are_valid(
    speed_array
):

    return values_match_allowed(
        speed_array,
        VALID_SPEEDS,
        atol=1e-5
    )


# ================================================================
# 7. SINUSOIDAL TIMESTEP EMBEDDING
# ================================================================

class SinusoidalPositionEmbedding(
    nn.Module
):

    def __init__(
        self,
        dim
    ):

        super().__init__()

        self.dim = dim


    def forward(
        self,
        t
    ):

        t = t.float()

        half_dim = (
            self.dim // 2
        )

        scale = (
            math.log(10000) /
            (
                half_dim - 1
            )
        )

        frequencies = torch.exp(

            torch.arange(
                half_dim,
                device=t.device
            )

            * -scale
        )

        embeddings = (

            t[:, None] *
            frequencies[None, :]

        )

        embeddings = torch.cat(
            [
                embeddings.sin(),
                embeddings.cos()
            ],
            dim=1
        )

        return embeddings


# ================================================================
# 8. CONDITIONAL RESIDUAL BLOCK
# ================================================================

class ConditionalResidualBlock(
    nn.Module
):

    def __init__(
        self,
        in_channels,
        out_channels,
        condition_dim
    ):

        super().__init__()


        self.norm1 = nn.GroupNorm(
            8,
            in_channels
        )


        self.conv1 = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size=3,
            padding=1
        )


        self.condition_projection = (
            nn.Linear(
                condition_dim,
                out_channels
            )
        )


        self.norm2 = nn.GroupNorm(
            8,
            out_channels
        )


        self.conv2 = nn.Conv1d(
            out_channels,
            out_channels,
            kernel_size=3,
            padding=1
        )


        if in_channels == out_channels:

            self.residual = nn.Identity()

        else:

            self.residual = nn.Conv1d(
                in_channels,
                out_channels,
                kernel_size=1
            )


    def forward(
        self,
        x,
        condition
    ):

        h = self.norm1(x)

        h = F.silu(h)

        h = self.conv1(h)


        condition_term = (
            self.condition_projection(
                condition
            )
        )


        h = (
            h +
            condition_term[:, :, None]
        )


        h = self.norm2(h)

        h = F.silu(h)

        h = self.conv2(h)


        return (
            h +
            self.residual(x)
        )


# ================================================================
# 9. GRAVITY + SPEED CONDITIONAL 1D U-NET
# ================================================================

class GravitySpeedUNet1D(
    nn.Module
):

    def __init__(self):

        super().__init__()


        # Timestep embedding

        self.time_embedding = nn.Sequential(

            SinusoidalPositionEmbedding(
                64
            ),

            nn.Linear(
                64,
                COND_DIM
            ),

            nn.SiLU(),

            nn.Linear(
                COND_DIM,
                COND_DIM
            )
        )


        # Gravity embedding

        self.gravity_embedding = nn.Sequential(

            nn.Linear(
                1,
                64
            ),

            nn.SiLU(),

            nn.Linear(
                64,
                COND_DIM
            )
        )


        # Speed embedding

        self.speed_embedding = nn.Sequential(

            nn.Linear(
                1,
                64
            ),

            nn.SiLU(),

            nn.Linear(
                64,
                COND_DIM
            )
        )


        # Input

        self.input_conv = nn.Conv1d(
            N_CHANNELS,
            BASE_CHANNELS,
            kernel_size=3,
            padding=1
        )


        # Encoder 1

        self.block1 = (
            ConditionalResidualBlock(
                BASE_CHANNELS,
                BASE_CHANNELS,
                COND_DIM
            )
        )


        self.down1 = nn.Conv1d(
            BASE_CHANNELS,
            BASE_CHANNELS * 2,
            kernel_size=4,
            stride=2,
            padding=1
        )


        # Encoder 2

        self.block2 = (
            ConditionalResidualBlock(
                BASE_CHANNELS * 2,
                BASE_CHANNELS * 2,
                COND_DIM
            )
        )


        self.down2 = nn.Conv1d(
            BASE_CHANNELS * 2,
            BASE_CHANNELS * 4,
            kernel_size=4,
            stride=2,
            padding=1
        )


        # Bottleneck

        self.mid1 = (
            ConditionalResidualBlock(
                BASE_CHANNELS * 4,
                BASE_CHANNELS * 4,
                COND_DIM
            )
        )


        self.mid2 = (
            ConditionalResidualBlock(
                BASE_CHANNELS * 4,
                BASE_CHANNELS * 4,
                COND_DIM
            )
        )


        # Decoder 2

        self.up2 = nn.ConvTranspose1d(
            BASE_CHANNELS * 4,
            BASE_CHANNELS * 2,
            kernel_size=4,
            stride=2,
            padding=1
        )


        self.up_block2 = (
            ConditionalResidualBlock(
                BASE_CHANNELS * 4,
                BASE_CHANNELS * 2,
                COND_DIM
            )
        )


        # Decoder 1

        self.up1 = nn.ConvTranspose1d(
            BASE_CHANNELS * 2,
            BASE_CHANNELS,
            kernel_size=4,
            stride=2,
            padding=1
        )


        self.up_block1 = (
            ConditionalResidualBlock(
                BASE_CHANNELS * 2,
                BASE_CHANNELS,
                COND_DIM
            )
        )


        # Output

        self.output_norm = nn.GroupNorm(
            8,
            BASE_CHANNELS
        )


        self.output_conv = nn.Conv1d(
            BASE_CHANNELS,
            N_CHANNELS,
            kernel_size=3,
            padding=1
        )


    def forward(
        self,
        x,
        diffusion_t,
        gravity,
        speed
    ):

        # ----------------------------------------------------------
        # Diffusion timestep
        # ----------------------------------------------------------

        time_condition = (
            self.time_embedding(
                diffusion_t
            )
        )


        # ----------------------------------------------------------
        # Gravity
        #
        # Moon 0.17 -> 0
        # Earth 1.00 -> 1
        # Mars 0.38 -> ~0.253
        # ----------------------------------------------------------

        gravity_scaled = (

            (
                gravity -
                MOON_GRAVITY
            )

            /

            (
                EARTH_GRAVITY -
                MOON_GRAVITY
            )

        )


        gravity_condition = (
            self.gravity_embedding(
                gravity_scaled[
                    :,
                    None
                ]
            )
        )


        # ----------------------------------------------------------
        # Walking speed
        #
        # 1.11 -> 0
        # 1.39 -> 1
        # ----------------------------------------------------------

        speed_scaled = (

            (
                speed -
                MIN_SPEED
            )

            /

            (
                MAX_SPEED -
                MIN_SPEED
            )

        )


        speed_condition = (
            self.speed_embedding(
                speed_scaled[
                    :,
                    None
                ]
            )
        )


        # Combined condition

        condition = (

            time_condition +

            gravity_condition +

            speed_condition

        )


        # Encoder

        x = self.input_conv(x)


        skip1 = self.block1(
            x,
            condition
        )


        x = self.down1(
            skip1
        )


        skip2 = self.block2(
            x,
            condition
        )


        x = self.down2(
            skip2
        )


        # Bottleneck

        x = self.mid1(
            x,
            condition
        )


        x = self.mid2(
            x,
            condition
        )


        # Decoder

        x = self.up2(x)


        x = torch.cat(
            [
                x,
                skip2
            ],
            dim=1
        )


        x = self.up_block2(
            x,
            condition
        )


        x = self.up1(x)


        x = torch.cat(
            [
                x,
                skip1
            ],
            dim=1
        )


        x = self.up_block1(
            x,
            condition
        )


        x = self.output_norm(x)

        x = F.silu(x)

        x = self.output_conv(x)


        return x


# ================================================================
# 10. CREATE GLOBAL DIFFUSION SCHEDULE
# ================================================================

betas = torch.linspace(
    BETA_START,
    BETA_END,
    DIFFUSION_STEPS,
    device=device
)


alphas = (
    1.0 -
    betas
)


alpha_bar = torch.cumprod(
    alphas,
    dim=0
)


alpha_bar_previous = torch.cat(
    [
        torch.ones(
            1,
            device=device
        ),
        alpha_bar[:-1]
    ]
)


sqrt_alpha_bar = torch.sqrt(
    alpha_bar
)


sqrt_one_minus_alpha_bar = torch.sqrt(
    1.0 -
    alpha_bar
)


sqrt_reciprocal_alpha = torch.sqrt(
    1.0 /
    alphas
)


posterior_variance = (

    betas *

    (
        1.0 -
        alpha_bar_previous
    )

    /

    (
        1.0 -
        alpha_bar
    )

)


# ================================================================
# 11. FORWARD DIFFUSION
# ================================================================

def q_sample(
    x0,
    t,
    noise
):

    signal_coefficient = (
        sqrt_alpha_bar[
            t
        ].view(
            -1,
            1,
            1
        )
    )


    noise_coefficient = (
        sqrt_one_minus_alpha_bar[
            t
        ].view(
            -1,
            1,
            1
        )
    )


    return (

        signal_coefficient *
        x0

        +

        noise_coefficient *
        noise

    )


# ================================================================
# 12. LOAD ONE FOLD
#
# CRITICAL:
# test_x.npy is deliberately NOT loaded.
# ================================================================

def load_fold_data(
    fold_name
):

    fold_dir = os.path.join(
        ROOT,
        fold_name
    )


    shapes = pd.read_csv(
        os.path.join(
            fold_dir,
            "tensor_shapes.csv"
        )
    )


    def get_shape(
        dataset_name
    ):

        row = shapes.loc[

            shapes[
                "dataset"
            ] == dataset_name,

            [
                "n_intervals",
                "n_channels",
                "n_points"
            ]

        ].iloc[0]

        return tuple(
            row.astype(int)
        )


    train_shape = get_shape(
        "train"
    )

    val_shape = get_shape(
        "validation"
    )

    test_shape = get_shape(
        "test"
    )


    # ------------------------------------------------------------
    # Load TRAIN and VALIDATION EMG only
    # ------------------------------------------------------------

    train_x = np.load(

        os.path.join(
            fold_dir,
            "train_x.npy"
        )

    ).reshape(

        train_shape,
        order="F"

    ).astype(
        np.float32
    )


    val_x = np.load(

        os.path.join(
            fold_dir,
            "val_x.npy"
        )

    ).reshape(

        val_shape,
        order="F"

    ).astype(
        np.float32
    )


    # ------------------------------------------------------------
    # Gravity labels
    # ------------------------------------------------------------

    train_g = np.load(

        os.path.join(
            fold_dir,
            "train_gravity.npy"
        )

    ).astype(
        np.float32
    )


    val_g = np.load(

        os.path.join(
            fold_dir,
            "val_gravity.npy"
        )

    ).astype(
        np.float32
    )


    test_g = np.load(

        os.path.join(
            fold_dir,
            "test_gravity.npy"
        )

    ).astype(
        np.float32
    )


    # ------------------------------------------------------------
    # Metadata
    # ------------------------------------------------------------

    train_meta = pd.read_csv(
        os.path.join(
            fold_dir,
            "train_metadata.csv"
        )
    )


    val_meta = pd.read_csv(
        os.path.join(
            fold_dir,
            "val_metadata.csv"
        )
    )


    test_meta = pd.read_csv(
        os.path.join(
            fold_dir,
            "test_metadata.csv"
        )
    )


    normalization = pd.read_csv(
        os.path.join(
            fold_dir,
            "normalization.csv"
        )
    )


    fold_info = pd.read_csv(
        os.path.join(
            fold_dir,
            "fold_info.csv"
        )
    )


    # ------------------------------------------------------------
    # Speeds
    # ------------------------------------------------------------

    train_speed = (
        train_meta[
            "speed"
        ].to_numpy(
            dtype=np.float32
        )
    )


    val_speed = (
        val_meta[
            "speed"
        ].to_numpy(
            dtype=np.float32
        )
    )


    test_speed = (
        test_meta[
            "speed"
        ].to_numpy(
            dtype=np.float32
        )
    )


    # ------------------------------------------------------------
    # Hard safety checks
    # ------------------------------------------------------------

    assert train_shape[1:] == (
        11,
        256
    )

    assert val_shape[1:] == (
        11,
        256
    )

    assert test_shape[1:] == (
        11,
        256
    )


    assert np.isfinite(
        train_x
    ).all()

    assert np.isfinite(
        val_x
    ).all()


    assert values_match_allowed(
        train_g,
        [
            MOON_GRAVITY,
            EARTH_GRAVITY
        ]
    )


    assert values_match_allowed(
        val_g,
        [
            MOON_GRAVITY,
            EARTH_GRAVITY
        ]
    )


    assert np.all(
        np.isclose(
            test_g,
            MARS_GRAVITY,
            atol=1e-5
        )
    )


    assert not np.any(
        np.isclose(
            train_g,
            MARS_GRAVITY,
            atol=1e-5
        )
    )


    assert not np.any(
        np.isclose(
            val_g,
            MARS_GRAVITY,
            atol=1e-5
        )
    )


    assert speeds_are_valid(
        train_speed
    )


    assert speeds_are_valid(
        val_speed
    )


    assert speeds_are_valid(
        test_speed
    )


    assert len(
        train_meta
    ) == train_shape[0]


    assert len(
        val_meta
    ) == val_shape[0]


    assert len(
        test_meta
    ) == test_shape[0]


    return {

        "fold_dir":
            fold_dir,

        "train_x":
            train_x,

        "val_x":
            val_x,

        "train_g":
            train_g,

        "val_g":
            val_g,

        "test_g":
            test_g,

        "train_speed":
            train_speed,

        "val_speed":
            val_speed,

        "test_speed":
            test_speed,

        "train_meta":
            train_meta,

        "val_meta":
            val_meta,

        "test_meta":
            test_meta,

        "normalization":
            normalization,

        "fold_info":
            fold_info,

        "train_shape":
            train_shape,

        "val_shape":
            val_shape,

        "test_shape":
            test_shape
    }


# ================================================================
# 13. GENERATION FUNCTION
# ================================================================

@torch.no_grad()
def generate_conditioned_emg(
    model,
    gravity_value,
    speed_values,
    batch_size=32
):

    model.eval()


    speed_values = np.asarray(
        speed_values,
        dtype=np.float32
    )


    n_samples = len(
        speed_values
    )


    generated_batches = []


    for start in range(
        0,
        n_samples,
        batch_size
    ):

        end = min(
            start + batch_size,
            n_samples
        )


        current_n = (
            end -
            start
        )


        current_speed = torch.tensor(
            speed_values[
                start:end
            ],
            dtype=torch.float32,
            device=device
        )


        gravity = torch.full(
            (
                current_n,
            ),
            float(
                gravity_value
            ),
            dtype=torch.float32,
            device=device
        )


        # Start from Gaussian noise

        x = torch.randn(
            current_n,
            N_CHANNELS,
            SIGNAL_LENGTH,
            device=device
        )


        # Reverse diffusion

        for step in reversed(
            range(
                DIFFUSION_STEPS
            )
        ):

            t = torch.full(
                (
                    current_n,
                ),
                step,
                dtype=torch.long,
                device=device
            )


            predicted_noise = model(
                x,
                t,
                gravity,
                current_speed
            )


            mean = (

                sqrt_reciprocal_alpha[
                    step
                ]

                *

                (

                    x

                    -

                    (

                        betas[
                            step
                        ]

                        /

                        sqrt_one_minus_alpha_bar[
                            step
                        ]

                    )

                    *

                    predicted_noise

                )

            )


            if step > 0:

                x = (

                    mean

                    +

                    torch.sqrt(
                        posterior_variance[
                            step
                        ]
                    )

                    *

                    torch.randn_like(
                        x
                    )

                )

            else:

                x = mean


        generated_batches.append(
            x.cpu().numpy()
        )


    return np.concatenate(
        generated_batches,
        axis=0
    )


# ================================================================
# 14. MASTER SUMMARY STORAGE
# ================================================================

master_summary = []


# ================================================================
# 15. TRAIN ALL 8 LOSO FOLDS
# ================================================================

for fold_index, fold_name in enumerate(
    EXPECTED_FOLDS,
    start=1
):


    print("\n\n")
    print("=" * 70)
    print(
        f"STARTING {fold_name}"
    )
    print("=" * 70)


    fold_output = os.path.join(
        OUTPUT_ROOT,
        fold_name
    )


    os.makedirs(
        fold_output,
        exist_ok=True
    )


    fold_summary_path = os.path.join(
        fold_output,
        "fold_summary.json"
    )


    # ------------------------------------------------------------
    # Resume completed fold
    # ------------------------------------------------------------

    if (
        RESUME_COMPLETED_FOLDS
        and
        os.path.exists(
            fold_summary_path
        )
    ):

        print(
            "Completed fold found — skipping retraining."
        )


        with open(
            fold_summary_path,
            "r"
        ) as file:

            saved_summary = json.load(
                file
            )


        master_summary.append(
            saved_summary
        )

        continue


    # ------------------------------------------------------------
    # Set fixed training seed
    # ------------------------------------------------------------

    set_seed(
        BASE_SEED
    )


    # ------------------------------------------------------------
    # Load fold
    # ------------------------------------------------------------

    data = load_fold_data(
        fold_name
    )


    train_x = data[
        "train_x"
    ]

    val_x = data[
        "val_x"
    ]


    train_g = data[
        "train_g"
    ]

    val_g = data[
        "val_g"
    ]


    train_speed = data[
        "train_speed"
    ]

    val_speed = data[
        "val_speed"
    ]

    test_speed = data[
        "test_speed"
    ]


    test_shape = data[
        "test_shape"
    ]


    normalization = data[
        "normalization"
    ]


    fold_info = data[
        "fold_info"
    ]


    test_participant = str(
        fold_info[
            "test_participant"
        ].iloc[0]
    )


    validation_participant = str(
        fold_info[
            "validation_participant"
        ].iloc[0]
    )


    print(
        "Test participant:",
        test_participant
    )


    print(
        "Validation participant:",
        validation_participant
    )


    print(
        "Train shape:",
        train_x.shape
    )


    print(
        "Validation shape:",
        val_x.shape
    )


    print(
        "Mars generation count:",
        test_shape[0]
    )


    print(
        "Training speed counts:",
        np.unique(
            train_speed,
            return_counts=True
        )
    )


    print(
        "Validation speed counts:",
        np.unique(
            val_speed,
            return_counts=True
        )
    )


    print(
        "Generation speed counts:",
        np.unique(
            test_speed,
            return_counts=True
        )
    )


    # ------------------------------------------------------------
    # Torch tensors
    # ------------------------------------------------------------

    train_x_tensor = torch.from_numpy(
        train_x
    )


    train_g_tensor = torch.from_numpy(
        train_g
    )


    train_speed_tensor = torch.from_numpy(
        train_speed
    )


    val_x_tensor = torch.from_numpy(
        val_x
    ).to(device)


    val_g_tensor = torch.from_numpy(
        val_g
    ).to(device)


    val_speed_tensor = torch.from_numpy(
        val_speed
    ).to(device)


    # ------------------------------------------------------------
    # Deterministic training loader
    # ------------------------------------------------------------

    loader_generator = (
        torch.Generator()
    )


    loader_generator.manual_seed(
        BASE_SEED
    )


    train_dataset = TensorDataset(
        train_x_tensor,
        train_g_tensor,
        train_speed_tensor
    )


    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        drop_last=False,
        num_workers=0,
        generator=loader_generator
    )


    # ------------------------------------------------------------
    # Fixed validation noise/timesteps
    # ------------------------------------------------------------

    validation_generator = (
        torch.Generator()
    )


    validation_generator.manual_seed(
        BASE_SEED + 1000
    )


    val_t_fixed = torch.randint(
        low=0,
        high=DIFFUSION_STEPS,
        size=(
            len(val_x),
        ),
        generator=validation_generator
    ).to(device)


    val_noise_fixed = torch.randn(
        val_x.shape,
        generator=validation_generator
    ).to(device)


    # ------------------------------------------------------------
    # Fresh model for this LOSO fold
    # ------------------------------------------------------------

    model = GravitySpeedUNet1D().to(
        device
    )


    if fold_index == 1:

        parameter_count = sum(
            parameter.numel()
            for parameter
            in model.parameters()
        )


        print(
            "Model parameters:",
            f"{parameter_count:,}"
        )


    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )


    best_model_path = os.path.join(
        fold_output,
        "best_model.pt"
    )


    # ------------------------------------------------------------
    # Validation function
    # ------------------------------------------------------------

    @torch.no_grad()
    def calculate_validation_loss():

        model.eval()


        noisy_validation = q_sample(
            val_x_tensor,
            val_t_fixed,
            val_noise_fixed
        )


        predicted_noise = model(
            noisy_validation,
            val_t_fixed,
            val_g_tensor,
            val_speed_tensor
        )


        loss = F.mse_loss(
            predicted_noise,
            val_noise_fixed
        )


        return float(
            loss.item()
        )


    # ------------------------------------------------------------
    # Training
    # ------------------------------------------------------------

    best_validation_loss = float(
        "inf"
    )


    best_epoch = 0


    epochs_without_improvement = 0


    history = []


    stop_reason = (
        "maximum_epochs"
    )


    for epoch in range(
        1,
        MAX_EPOCHS + 1
    ):

        model.train()


        running_loss = 0.0

        sample_count = 0


        for (
            batch_x,
            batch_g,
            batch_speed
        ) in train_loader:


            batch_x = batch_x.to(
                device
            )


            batch_g = batch_g.to(
                device
            )


            batch_speed = (
                batch_speed.to(
                    device
                )
            )


            current_batch_size = (
                batch_x.shape[0]
            )


            # Random timestep

            t = torch.randint(
                low=0,
                high=DIFFUSION_STEPS,
                size=(
                    current_batch_size,
                ),
                device=device
            )


            # Noise

            noise = torch.randn_like(
                batch_x
            )


            # Forward diffusion

            noisy_x = q_sample(
                batch_x,
                t,
                noise
            )


            # Predict noise

            predicted_noise = model(
                noisy_x,
                t,
                batch_g,
                batch_speed
            )


            loss = F.mse_loss(
                predicted_noise,
                noise
            )


            optimizer.zero_grad(
                set_to_none=True
            )


            loss.backward()


            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0
            )


            optimizer.step()


            running_loss += (
                loss.item() *
                current_batch_size
            )


            sample_count += (
                current_batch_size
            )


        train_loss = (
            running_loss /
            sample_count
        )


        validation_loss = (
            calculate_validation_loss()
        )


        history.append(
            {
                "epoch":
                    epoch,

                "train_loss":
                    train_loss,

                "validation_loss":
                    validation_loss
            }
        )


        # Best model

        if (
            validation_loss <
            best_validation_loss
        ):

            best_validation_loss = (
                validation_loss
            )


            best_epoch = epoch


            epochs_without_improvement = 0


            torch.save(
                {
                    "epoch":
                        epoch,

                    "model_state_dict":
                        model.state_dict(),

                    "optimizer_state_dict":
                        optimizer.state_dict(),

                    "validation_loss":
                        validation_loss,

                    "test_participant":
                        test_participant,

                    "validation_participant":
                        validation_participant
                },
                best_model_path
            )


        else:

            epochs_without_improvement += 1


        # Progress

        if (
            epoch == 1
            or
            epoch % 10 == 0
        ):

            print(

                f"{fold_name} | "
                f"Epoch {epoch:03d} | "

                f"Train "
                f"{train_loss:.6f} | "

                f"Val "
                f"{validation_loss:.6f} | "

                f"Best "
                f"{best_validation_loss:.6f} | "

                f"No improvement "
                f"{epochs_without_improvement}/"
                f"{PATIENCE}"

            )


        # Early stopping

        if (
            epochs_without_improvement >=
            PATIENCE
        ):

            stop_reason = (
                "early_stopping"
            )

            print(
                "Early stopping triggered."
            )

            break


    epochs_ran = epoch


    # ------------------------------------------------------------
    # Save history
    # ------------------------------------------------------------

    history_df = pd.DataFrame(
        history
    )


    history_df.to_csv(
        os.path.join(
            fold_output,
            "training_history.csv"
        ),
        index=False
    )


    # ------------------------------------------------------------
    # Reload best checkpoint
    # ------------------------------------------------------------

    checkpoint = torch.load(
        best_model_path,
        map_location=device
    )


    model.load_state_dict(
        checkpoint[
            "model_state_dict"
        ]
    )


    model.eval()


    # ------------------------------------------------------------
    # Generate unseen Mars
    #
    # Reset generation seed so generation does not depend on
    # the number of epochs used during training.
    # ------------------------------------------------------------

    generation_seed = (
        BASE_SEED +
        10000 +
        fold_index
    )


    set_seed(
        generation_seed
    )


    generated_mars_normalized = (
        generate_conditioned_emg(
            model=model,
            gravity_value=MARS_GRAVITY,
            speed_values=test_speed,
            batch_size=BATCH_SIZE
        )
    )


    assert (
        generated_mars_normalized.shape
        ==
        test_shape
    )


    assert np.isfinite(
        generated_mars_normalized
    ).all()


    # ------------------------------------------------------------
    # Inverse training-only normalization
    # ------------------------------------------------------------

    training_mean = (
        normalization[
            "training_mean"
        ].to_numpy(
            dtype=np.float32
        )
    )


    training_sd = (
        normalization[
            "training_sd"
        ].to_numpy(
            dtype=np.float32
        )
    )


    generated_mars_original = (

        generated_mars_normalized

        *

        training_sd[
            None,
            :,
            None
        ]

        +

        training_mean[
            None,
            :,
            None
        ]

    )


    assert np.isfinite(
        generated_mars_original
    ).all()


    # ------------------------------------------------------------
    # Negative-value audit only
    #
    # DO NOT clip.
    # ------------------------------------------------------------

    negative_fraction = float(

        np.mean(
            generated_mars_original <
            0
        )

    )


    # ------------------------------------------------------------
    # Save generated tensors
    # ------------------------------------------------------------

    np.save(
        os.path.join(
            fold_output,
            "generated_mars_normalized.npy"
        ),
        generated_mars_normalized
    )


    np.save(
        os.path.join(
            fold_output,
            "generated_mars_original_scale.npy"
        ),
        generated_mars_original
    )


    np.save(
        os.path.join(
            fold_output,
            "generated_mars_speed.npy"
        ),
        test_speed
    )


    # ------------------------------------------------------------
    # Save generated-condition table
    #
    # IMPORTANT:
    # These synthetic samples are NOT paired one-to-one with
    # individual real Mars intervals.
    # ------------------------------------------------------------

    generated_conditions = pd.DataFrame(
        {
            "generated_sample_id":
                np.arange(
                    1,
                    len(test_speed) + 1
                ),

            "gravity":
                np.full(
                    len(test_speed),
                    MARS_GRAVITY
                ),

            "speed":
                test_speed
        }
    )


    generated_conditions.to_csv(
        os.path.join(
            fold_output,
            "generated_conditions.csv"
        ),
        index=False
    )


    # ------------------------------------------------------------
    # Speed counts
    # ------------------------------------------------------------

    generated_111 = int(
        np.sum(
            np.isclose(
                test_speed,
                1.11,
                atol=1e-5
            )
        )
    )


    generated_139 = int(
        np.sum(
            np.isclose(
                test_speed,
                1.39,
                atol=1e-5
            )
        )
    )


    # ------------------------------------------------------------
    # Fold summary
    # ------------------------------------------------------------

    fold_summary = {

        "fold":
            fold_index,

        "fold_name":
            fold_name,

        "test_participant":
            test_participant,

        "validation_participant":
            validation_participant,

        "train_n":
            int(
                train_x.shape[0]
            ),

        "validation_n":
            int(
                val_x.shape[0]
            ),

        "mars_generated_n":
            int(
                test_shape[0]
            ),

        "channels":
            N_CHANNELS,

        "points":
            SIGNAL_LENGTH,

        "condition_variables":
            "gravity+walking_speed",

        "training_gravities":
            "0.17;1.00",

        "generated_gravity":
            MARS_GRAVITY,

        "training_seed":
            BASE_SEED,

        "generation_seed":
            generation_seed,

        "best_epoch":
            int(
                checkpoint[
                    "epoch"
                ]
            ),

        "epochs_ran":
            int(
                epochs_ran
            ),

        "best_validation_loss":
            float(
                checkpoint[
                    "validation_loss"
                ]
            ),

        "stop_reason":
            stop_reason,

        "generated_1.11_n":
            generated_111,

        "generated_1.39_n":
            generated_139,

        "negative_original_fraction":
            negative_fraction,

        "generated_finite":
            bool(
                np.isfinite(
                    generated_mars_original
                ).all()
            ),

        "mars_emg_loaded":
            False,

        "mars_emg_used_for_training":
            False,

        "mars_emg_used_for_validation":
            False,

        "mars_emg_used_for_model_selection":
            False
    }


    # Save fold summary

    with open(
        fold_summary_path,
        "w"
    ) as file:

        json.dump(
            fold_summary,
            file,
            indent=2
        )


    master_summary.append(
        fold_summary
    )


    # ------------------------------------------------------------
    # Save fold configuration
    # ------------------------------------------------------------

    configuration = {

        "base_seed":
            BASE_SEED,

        "fold":
            fold_index,

        "test_participant":
            test_participant,

        "validation_participant":
            validation_participant,

        "n_channels":
            N_CHANNELS,

        "signal_length":
            SIGNAL_LENGTH,

        "base_channels":
            BASE_CHANNELS,

        "condition_dim":
            COND_DIM,

        "diffusion_steps":
            DIFFUSION_STEPS,

        "batch_size":
            BATCH_SIZE,

        "learning_rate":
            LEARNING_RATE,

        "weight_decay":
            WEIGHT_DECAY,

        "max_epochs":
            MAX_EPOCHS,

        "early_stopping_patience":
            PATIENCE,

        "beta_start":
            BETA_START,

        "beta_end":
            BETA_END,

        "moon_gravity":
            MOON_GRAVITY,

        "mars_gravity":
            MARS_GRAVITY,

        "earth_gravity":
            EARTH_GRAVITY,

        "walking_speeds":
            [
                1.11,
                1.39
            ],

        "conditioning":
            [
                "gravity",
                "walking_speed"
            ],

        "test_emg_loaded":
            False
    }


    with open(
        os.path.join(
            fold_output,
            "configuration.json"
        ),
        "w"
    ) as file:

        json.dump(
            configuration,
            file,
            indent=2
        )


    # ------------------------------------------------------------
    # Fold completion report
    # ------------------------------------------------------------

    print("\n")
    print("-" * 70)
    print(
        f"{fold_name} COMPLETE"
    )
    print("-" * 70)

    print(
        "Best epoch:",
        checkpoint["epoch"]
    )

    print(
        "Best validation loss:",
        checkpoint[
            "validation_loss"
        ]
    )

    print(
        "Generated shape:",
        generated_mars_original.shape
    )

    print(
        "Generated 1.11:",
        generated_111
    )

    print(
        "Generated 1.39:",
        generated_139
    )

    print(
        "Negative fraction:",
        negative_fraction
    )

    print(
        "Mars EMG loaded:",
        False
    )


    # ------------------------------------------------------------
    # Clean GPU memory before next fold
    # ------------------------------------------------------------

    del model
    del optimizer

    del train_x_tensor
    del train_g_tensor
    del train_speed_tensor

    del val_x_tensor
    del val_g_tensor
    del val_speed_tensor

    del train_dataset
    del train_loader

    del generated_mars_normalized
    del generated_mars_original

    gc.collect()

    torch.cuda.empty_cache()


# ================================================================
# 16. CREATE MASTER SUMMARY
# ================================================================

master_summary_df = pd.DataFrame(
    master_summary
)


master_summary_df = (
    master_summary_df
    .sort_values(
        "fold"
    )
    .reset_index(
        drop=True
    )
)


MASTER_SUMMARY_PATH = os.path.join(
    OUTPUT_ROOT,
    "GravDiff_All8_Master_Summary.csv"
)


master_summary_df.to_csv(
    MASTER_SUMMARY_PATH,
    index=False
)


# ================================================================
# 17. GLOBAL SAFETY AUDIT
# ================================================================

assert len(
    master_summary_df
) == 8


assert master_summary_df[
    "generated_finite"
].all()


assert not master_summary_df[
    "mars_emg_loaded"
].any()


assert not master_summary_df[
    "mars_emg_used_for_training"
].any()


assert not master_summary_df[
    "mars_emg_used_for_validation"
].any()


assert not master_summary_df[
    "mars_emg_used_for_model_selection"
].any()


# Expected Mars generation counts

EXPECTED_TEST_N = np.array(
    [
        104,
        57,
        52,
        55,
        71,
        61,
        56,
        111
    ]
)


assert np.array_equal(

    master_summary_df[
        "mars_generated_n"
    ].to_numpy(
        dtype=int
    ),

    EXPECTED_TEST_N

)


# ================================================================
# 18. SAVE README
# ================================================================

README_TEXT = """
GRAVDIFF-EMG — ALL 8 LOSO FOLDS

Final modeling design:
- 11 retained EMG channels
- 256 time-normalized points per td-to-td interval
- conditional 1D DDPM
- conditioning variables:
    1. gravity
    2. walking speed
- training gravity:
    0.17g and 1.00g only
- validation gravity:
    0.17g and 1.00g only
- generated unseen gravity:
    0.38g
- walking speeds:
    1.11 and 1.39

IMPORTANT TEST FIREWALL:
The real Mars EMG arrays (test_x.npy) were not loaded by this
training/generation script.

Mars metadata were used only to determine:
- number of synthetic samples
- walking-speed condition

Generated samples are stochastic synthetic samples and are NOT
paired one-to-one with individual real Mars intervals.

Therefore, later evaluation should not treat generated sample i and
real Mars sample i as a matched pair simply because their row numbers
are equal.

No generated negative envelope values were clipped during this stage.
"""


with open(
    os.path.join(
        OUTPUT_ROOT,
        "README.txt"
    ),
    "w"
) as file:

    file.write(
        README_TEXT
    )


# ================================================================
# 19. ZIP ALL FINAL TRAINING OUTPUTS
# ================================================================

ZIP_BASE = (
    "/content/"
    "GravDiff_All8_GravitySpeed_Results"
)


if os.path.exists(
    ZIP_BASE + ".zip"
):

    os.remove(
        ZIP_BASE + ".zip"
    )


shutil.make_archive(
    ZIP_BASE,
    "zip",
    root_dir="/content",
    base_dir="GravDiff_All8_GravitySpeed"
)


# ================================================================
# 20. FINAL REPORT
# ================================================================

print("\n\n")
print("=" * 75)
print("ALL 8 LOSO FOLDS COMPLETE")
print("=" * 75)


display_columns = [
    "fold",
    "test_participant",
    "validation_participant",
    "train_n",
    "validation_n",
    "mars_generated_n",
    "best_epoch",
    "epochs_ran",
    "best_validation_loss",
    "stop_reason",
    "generated_1.11_n",
    "generated_1.39_n",
    "negative_original_fraction"
]


print(
    master_summary_df[
        display_columns
    ].to_string(
        index=False
    )
)


print("\nNumber of completed folds:")
print(
    len(
        master_summary_df
    )
)


print("\nAll generated tensors finite:")
print(
    master_summary_df[
        "generated_finite"
    ].all()
)


print("\nReal Mars EMG loaded during training:")
print(
    master_summary_df[
        "mars_emg_loaded"
    ].any()
)


print("\nExpected Mars counts matched:")
print(
    np.array_equal(
        master_summary_df[
            "mars_generated_n"
        ].to_numpy(
            dtype=int
        ),
        EXPECTED_TEST_N
    )
)


print("\nMaster summary:")
print(
    MASTER_SUMMARY_PATH
)


print("\nResults ZIP:")
print(
    ZIP_BASE + ".zip"
)


print("\nZIP exists:")
print(
    os.path.exists(
        ZIP_BASE + ".zip"
    )
)


print("\nZIP size MB:")
print(
    round(
        os.path.getsize(
            ZIP_BASE + ".zip"
        ) /
        (1024 ** 2),
        2
    )
)


print("\n" + "=" * 75)
print("TRAINING / GENERATION PHASE COMPLETE")
print("=" * 75)


print(
    "\nIMPORTANT: Real Mars EMG has still NOT been evaluated."
)


# ######################################################################
print('\n' + '='*70 + '\nSTEP 3/6: MARS EVALUATION PHASE 1\n' + '='*70)
# ######################################################################
# ================================================================
# GRAVDIFF-EMG
# HELD-OUT MARS EVALUATION — PHASE 1
#
# This is the FIRST time real Mars EMG is loaded for evaluation.
#
# Evaluation is UNPAIRED:
#   Generated sample i is NOT treated as corresponding to
#   real Mars interval i.
#
# Comparisons are stratified by walking speed.
#
# BASELINES:
#   1. Moon mean profile
#   2. Earth mean profile
#   3. Linear gravity interpolation:
#
#      Mars estimate =
#      Moon + w * (Earth - Moon)
#
#      w = (0.38 - 0.17) / (1.00 - 0.17)
#
# METRICS:
#   - Mean-profile MAE
#   - Mean-profile RMSE
#   - Mean-profile correlation
#   - Variability-profile MAE
#   - Wasserstein distance of interval activation distributions
#
# NO RETRAINING occurs in this cell.
# ================================================================


import os
import json
import shutil

import numpy as np
import pandas as pd

from scipy.stats import pearsonr
from scipy.stats import wasserstein_distance


# ================================================================
# 1. PATHS
# ================================================================

DATA_ROOT = "/content/GravDiff_Colab_Export"

RESULT_ROOT = (
    "/content/"
    "GravDiff_All8_GravitySpeed"
)

EVAL_ROOT = (
    "/content/"
    "GravDiff_Mars_Evaluation"
)

os.makedirs(
    EVAL_ROOT,
    exist_ok=True
)


# ================================================================
# 2. FOLDS
# ================================================================

FOLDS = [
    "Fold_01_Test_L_03",
    "Fold_02_Test_L_05",
    "Fold_03_Test_L_06",
    "Fold_04_Test_L_07",
    "Fold_05_Test_L_08",
    "Fold_06_Test_L_10",
    "Fold_07_Test_L_11",
    "Fold_08_Test_L_13"
]


MOON = 0.17
MARS = 0.38
EARTH = 1.00


INTERPOLATION_WEIGHT = (
    (MARS - MOON) /
    (EARTH - MOON)
)


print(
    "Linear interpolation weight toward Earth:"
)

print(
    INTERPOLATION_WEIGHT
)


# ================================================================
# 3. HELPERS
# ================================================================

def get_shape(
    shapes,
    dataset_name
):

    row = shapes.loc[
        shapes["dataset"] == dataset_name,
        [
            "n_intervals",
            "n_channels",
            "n_points"
        ]
    ].iloc[0]

    return tuple(
        row.astype(int)
    )


def profile_metrics(
    reference_profile,
    comparison_profile
):

    reference_flat = (
        reference_profile.reshape(-1)
    )

    comparison_flat = (
        comparison_profile.reshape(-1)
    )


    mae = np.mean(
        np.abs(
            reference_flat -
            comparison_flat
        )
    )


    rmse = np.sqrt(
        np.mean(
            (
                reference_flat -
                comparison_flat
            ) ** 2
        )
    )


    if (
        np.std(reference_flat) > 0
        and
        np.std(comparison_flat) > 0
    ):

        correlation = pearsonr(
            reference_flat,
            comparison_flat
        ).statistic

    else:

        correlation = np.nan


    return (
        float(mae),
        float(rmse),
        float(correlation)
    )


def average_channel_correlation(
    real_profile,
    comparison_profile
):

    correlations = []


    for ch in range(
        real_profile.shape[0]
    ):

        x = real_profile[ch]
        y = comparison_profile[ch]


        if (
            np.std(x) > 0
            and
            np.std(y) > 0
        ):

            r = pearsonr(
                x,
                y
            ).statistic

            correlations.append(
                r
            )


    if len(correlations) == 0:
        return np.nan


    return float(
        np.mean(
            correlations
        )
    )


# ================================================================
# 4. RESULT STORAGE
# ================================================================

summary_rows = []

channel_rows = []


# ================================================================
# 5. EVALUATE EVERY LOSO FOLD
# ================================================================

for fold_number, fold_name in enumerate(
    FOLDS,
    start=1
):

    print("\n")
    print("=" * 70)
    print(
        "EVALUATING:",
        fold_name
    )
    print("=" * 70)


    data_folder = os.path.join(
        DATA_ROOT,
        fold_name
    )


    result_folder = os.path.join(
        RESULT_ROOT,
        fold_name
    )


    # ============================================================
    # 5A. LOAD SHAPES
    # ============================================================

    shapes = pd.read_csv(
        os.path.join(
            data_folder,
            "tensor_shapes.csv"
        )
    )


    train_shape = get_shape(
        shapes,
        "train"
    )


    test_shape = get_shape(
        shapes,
        "test"
    )


    # ============================================================
    # 5B. LOAD TRAINING DATA
    # ============================================================

    train_x = np.load(
        os.path.join(
            data_folder,
            "train_x.npy"
        )
    ).reshape(
        train_shape,
        order="F"
    )


    train_g = np.load(
        os.path.join(
            data_folder,
            "train_gravity.npy"
        )
    )


    train_meta = pd.read_csv(
        os.path.join(
            data_folder,
            "train_metadata.csv"
        )
    )


    train_speed = (
        train_meta[
            "speed"
        ].to_numpy(
            dtype=float
        )
    )


    # ============================================================
    # 5C. OPEN THE HELD-OUT MARS FIREWALL
    #
    # This is the first evaluation use of real test EMG.
    # ============================================================

    real_mars = np.load(
        os.path.join(
            data_folder,
            "test_x.npy"
        )
    ).reshape(
        test_shape,
        order="F"
    )


    test_meta = pd.read_csv(
        os.path.join(
            data_folder,
            "test_metadata.csv"
        )
    )


    real_speed = (
        test_meta[
            "speed"
        ].to_numpy(
            dtype=float
        )
    )


    # ============================================================
    # 5D. LOAD GENERATED MARS
    # ============================================================

    generated_mars = np.load(
        os.path.join(
            result_folder,
            "generated_mars_normalized.npy"
        )
    )


    generated_speed = np.load(
        os.path.join(
            result_folder,
            "generated_mars_speed.npy"
        )
    )


    # ============================================================
    # 5E. SAFETY CHECKS
    # ============================================================

    assert real_mars.shape == (
        generated_mars.shape
    )


    assert real_mars.shape == (
        test_shape
    )


    assert np.isfinite(
        real_mars
    ).all()


    assert np.isfinite(
        generated_mars
    ).all()


    assert np.all(
        np.isclose(
            generated_speed,
            real_speed,
            atol=1e-5
        )
    )


    assert np.all(
        np.isclose(
            np.load(
                os.path.join(
                    data_folder,
                    "test_gravity.npy"
                )
            ),
            MARS,
            atol=1e-5
        )
    )


    test_participant = (
        fold_name.split(
            "_Test_"
        )[1]
    )


    print(
        "Participant:",
        test_participant
    )


    print(
        "Real Mars:",
        real_mars.shape
    )


    print(
        "Generated Mars:",
        generated_mars.shape
    )


    # ============================================================
    # 5F. EVALUATE SEPARATELY BY SPEED
    # ============================================================

    speeds = np.unique(
        real_speed
    )


    for speed in speeds:


        print(
            "\nSpeed:",
            speed
        )


        real_mask = np.isclose(
            real_speed,
            speed,
            atol=1e-5
        )


        generated_mask = np.isclose(
            generated_speed,
            speed,
            atol=1e-5
        )


        moon_mask = (

            np.isclose(
                train_speed,
                speed,
                atol=1e-5
            )

            &

            np.isclose(
                train_g,
                MOON,
                atol=1e-5
            )

        )


        earth_mask = (

            np.isclose(
                train_speed,
                speed,
                atol=1e-5
            )

            &

            np.isclose(
                train_g,
                EARTH,
                atol=1e-5
            )

        )


        real = real_mars[
            real_mask
        ]


        generated = generated_mars[
            generated_mask
        ]


        moon = train_x[
            moon_mask
        ]


        earth = train_x[
            earth_mask
        ]


        print(
            "Real n:",
            len(real)
        )


        print(
            "Generated n:",
            len(generated)
        )


        print(
            "Moon training n:",
            len(moon)
        )


        print(
            "Earth training n:",
            len(earth)
        )


        if (
            len(moon) == 0
            or
            len(earth) == 0
        ):

            raise RuntimeError(
                f"Missing training endpoint "
                f"for {fold_name}, speed {speed}"
            )


        # ========================================================
        # 5G. MEAN PROFILES
        # ========================================================

        real_mean = np.mean(
            real,
            axis=0
        )


        generated_mean = np.mean(
            generated,
            axis=0
        )


        moon_mean = np.mean(
            moon,
            axis=0
        )


        earth_mean = np.mean(
            earth,
            axis=0
        )


        linear_mean = (

            moon_mean

            +

            INTERPOLATION_WEIGHT

            *

            (
                earth_mean -
                moon_mean
            )

        )


        # ========================================================
        # 5H. VARIABILITY PROFILES
        # ========================================================

        real_sd = np.std(
            real,
            axis=0,
            ddof=1
        )


        generated_sd = np.std(
            generated,
            axis=0,
            ddof=1
        )


        variability_mae = float(
            np.mean(
                np.abs(
                    real_sd -
                    generated_sd
                )
            )
        )


        mean_real_sd = float(
            np.mean(
                real_sd
            )
        )


        mean_generated_sd = float(
            np.mean(
                generated_sd
            )
        )


        if mean_real_sd > 0:

            variability_ratio = (
                mean_generated_sd /
                mean_real_sd
            )

        else:

            variability_ratio = np.nan


        # ========================================================
        # 5I. MEAN-PROFILE METRICS
        # ========================================================

        (
            model_mae,
            model_rmse,
            model_corr
        ) = profile_metrics(
            real_mean,
            generated_mean
        )


        (
            moon_mae,
            moon_rmse,
            moon_corr
        ) = profile_metrics(
            real_mean,
            moon_mean
        )


        (
            earth_mae,
            earth_rmse,
            earth_corr
        ) = profile_metrics(
            real_mean,
            earth_mean
        )


        (
            linear_mae,
            linear_rmse,
            linear_corr
        ) = profile_metrics(
            real_mean,
            linear_mean
        )


        model_channel_corr = (
            average_channel_correlation(
                real_mean,
                generated_mean
            )
        )


        linear_channel_corr = (
            average_channel_correlation(
                real_mean,
                linear_mean
            )
        )


        # ========================================================
        # 5J. UNPAIRED DISTRIBUTIONAL METRIC
        #
        # For each interval/channel, calculate average activation
        # across the normalized interval.
        #
        # Then calculate Wasserstein distance between real and
        # generated interval distributions.
        # ========================================================

        real_activation = np.mean(
            real,
            axis=2
        )


        generated_activation = np.mean(
            generated,
            axis=2
        )


        channel_wasserstein = []


        for ch in range(
            real.shape[1]
        ):

            wd = wasserstein_distance(

                real_activation[
                    :,
                    ch
                ],

                generated_activation[
                    :,
                    ch
                ]

            )


            channel_wasserstein.append(
                wd
            )


        mean_wasserstein = float(
            np.mean(
                channel_wasserstein
            )
        )


        # ========================================================
        # 5K. SAVE SPEED-LEVEL SUMMARY
        # ========================================================

        summary_rows.append(
            {
                "fold":
                    fold_number,

                "participant":
                    test_participant,

                "speed":
                    float(speed),

                "real_n":
                    int(
                        len(real)
                    ),

                "generated_n":
                    int(
                        len(generated)
                    ),

                "moon_train_n":
                    int(
                        len(moon)
                    ),

                "earth_train_n":
                    int(
                        len(earth)
                    ),

                "model_mae":
                    model_mae,

                "model_rmse":
                    model_rmse,

                "model_profile_corr":
                    model_corr,

                "model_mean_channel_corr":
                    model_channel_corr,

                "moon_mae":
                    moon_mae,

                "moon_rmse":
                    moon_rmse,

                "moon_profile_corr":
                    moon_corr,

                "earth_mae":
                    earth_mae,

                "earth_rmse":
                    earth_rmse,

                "earth_profile_corr":
                    earth_corr,

                "linear_mae":
                    linear_mae,

                "linear_rmse":
                    linear_rmse,

                "linear_profile_corr":
                    linear_corr,

                "linear_mean_channel_corr":
                    linear_channel_corr,

                "model_variability_mae":
                    variability_mae,

                "generated_to_real_sd_ratio":
                    variability_ratio,

                "model_activation_wasserstein":
                    mean_wasserstein,

                "model_beats_linear_mae":
                    bool(
                        model_mae <
                        linear_mae
                    ),

                "model_beats_linear_rmse":
                    bool(
                        model_rmse <
                        linear_rmse
                    )
            }
        )


        # ========================================================
        # 5L. CHANNEL-LEVEL RESULTS
        # ========================================================

        for ch in range(
            real.shape[1]
        ):


            (
                ch_model_mae,
                ch_model_rmse,
                ch_model_corr
            ) = profile_metrics(

                real_mean[
                    ch
                ],

                generated_mean[
                    ch
                ]

            )


            (
                ch_linear_mae,
                ch_linear_rmse,
                ch_linear_corr
            ) = profile_metrics(

                real_mean[
                    ch
                ],

                linear_mean[
                    ch
                ]

            )


            channel_rows.append(
                {
                    "fold":
                        fold_number,

                    "participant":
                        test_participant,

                    "speed":
                        float(speed),

                    "channel_index":
                        ch + 1,

                    "model_mae":
                        ch_model_mae,

                    "model_rmse":
                        ch_model_rmse,

                    "model_corr":
                        ch_model_corr,

                    "linear_mae":
                        ch_linear_mae,

                    "linear_rmse":
                        ch_linear_rmse,

                    "linear_corr":
                        ch_linear_corr,

                    "activation_wasserstein":
                        float(
                            channel_wasserstein[
                                ch
                            ]
                        )
                }
            )


# ================================================================
# 6. CREATE DATAFRAMES
# ================================================================

summary_df = pd.DataFrame(
    summary_rows
)


channel_df = pd.DataFrame(
    channel_rows
)


# ================================================================
# 7. SAVE SPEED-LEVEL RESULTS
# ================================================================

SUMMARY_PATH = os.path.join(
    EVAL_ROOT,
    "Mars_Evaluation_By_Fold_Speed.csv"
)


summary_df.to_csv(
    SUMMARY_PATH,
    index=False
)


CHANNEL_PATH = os.path.join(
    EVAL_ROOT,
    "Mars_Evaluation_By_Channel.csv"
)


channel_df.to_csv(
    CHANNEL_PATH,
    index=False
)


# ================================================================
# 8. FOLD-LEVEL WEIGHTED SUMMARY
#
# Speeds are weighted by number of real Mars intervals.
# ================================================================

fold_rows = []


for fold in sorted(
    summary_df[
        "fold"
    ].unique()
):

    temp = summary_df[
        summary_df[
            "fold"
        ] == fold
    ].copy()


    weights = (
        temp[
            "real_n"
        ].to_numpy(
            dtype=float
        )
    )


    weights = (
        weights /
        weights.sum()
    )


    fold_rows.append(
        {
            "fold":
                int(fold),

            "participant":
                temp[
                    "participant"
                ].iloc[0],

            "model_mae":
                np.average(
                    temp[
                        "model_mae"
                    ],
                    weights=weights
                ),

            "linear_mae":
                np.average(
                    temp[
                        "linear_mae"
                    ],
                    weights=weights
                ),

            "moon_mae":
                np.average(
                    temp[
                        "moon_mae"
                    ],
                    weights=weights
                ),

            "earth_mae":
                np.average(
                    temp[
                        "earth_mae"
                    ],
                    weights=weights
                ),

            "model_rmse":
                np.average(
                    temp[
                        "model_rmse"
                    ],
                    weights=weights
                ),

            "linear_rmse":
                np.average(
                    temp[
                        "linear_rmse"
                    ],
                    weights=weights
                ),

            "model_profile_corr":
                np.average(
                    temp[
                        "model_profile_corr"
                    ],
                    weights=weights
                ),

            "linear_profile_corr":
                np.average(
                    temp[
                        "linear_profile_corr"
                    ],
                    weights=weights
                ),

            "activation_wasserstein":
                np.average(
                    temp[
                        "model_activation_wasserstein"
                    ],
                    weights=weights
                ),

            "generated_to_real_sd_ratio":
                np.average(
                    temp[
                        "generated_to_real_sd_ratio"
                    ],
                    weights=weights
                )
        }
    )


fold_df = pd.DataFrame(
    fold_rows
)


FOLD_PATH = os.path.join(
    EVAL_ROOT,
    "Mars_Evaluation_By_Participant.csv"
)


fold_df.to_csv(
    FOLD_PATH,
    index=False
)


# ================================================================
# 9. OVERALL PARTICIPANT-LEVEL SUMMARY
#
# Each held-out participant gets equal weight here.
# ================================================================

overall = pd.DataFrame(
    {
        "metric": [

            "Model MAE",
            "Linear interpolation MAE",
            "Moon baseline MAE",
            "Earth baseline MAE",

            "Model RMSE",
            "Linear interpolation RMSE",

            "Model profile correlation",
            "Linear profile correlation",

            "Model activation Wasserstein",

            "Generated / real variability ratio"
        ],

        "mean_across_participants": [

            fold_df[
                "model_mae"
            ].mean(),

            fold_df[
                "linear_mae"
            ].mean(),

            fold_df[
                "moon_mae"
            ].mean(),

            fold_df[
                "earth_mae"
            ].mean(),

            fold_df[
                "model_rmse"
            ].mean(),

            fold_df[
                "linear_rmse"
            ].mean(),

            fold_df[
                "model_profile_corr"
            ].mean(),

            fold_df[
                "linear_profile_corr"
            ].mean(),

            fold_df[
                "activation_wasserstein"
            ].mean(),

            fold_df[
                "generated_to_real_sd_ratio"
            ].mean()
        ],

        "sd_across_participants": [

            fold_df[
                "model_mae"
            ].std(
                ddof=1
            ),

            fold_df[
                "linear_mae"
            ].std(
                ddof=1
            ),

            fold_df[
                "moon_mae"
            ].std(
                ddof=1
            ),

            fold_df[
                "earth_mae"
            ].std(
                ddof=1
            ),

            fold_df[
                "model_rmse"
            ].std(
                ddof=1
            ),

            fold_df[
                "linear_rmse"
            ].std(
                ddof=1
            ),

            fold_df[
                "model_profile_corr"
            ].std(
                ddof=1
            ),

            fold_df[
                "linear_profile_corr"
            ].std(
                ddof=1
            ),

            fold_df[
                "activation_wasserstein"
            ].std(
                ddof=1
            ),

            fold_df[
                "generated_to_real_sd_ratio"
            ].std(
                ddof=1
            )
        ]
    }
)


OVERALL_PATH = os.path.join(
    EVAL_ROOT,
    "Mars_Evaluation_Overall.csv"
)


overall.to_csv(
    OVERALL_PATH,
    index=False
)


# ================================================================
# 10. MODEL VS LINEAR BASELINE COUNTS
# ================================================================

mae_wins = int(
    np.sum(
        fold_df[
            "model_mae"
        ] <
        fold_df[
            "linear_mae"
        ]
    )
)


rmse_wins = int(
    np.sum(
        fold_df[
            "model_rmse"
        ] <
        fold_df[
            "linear_rmse"
        ]
    )
)


# ================================================================
# 11. DISPLAY RESULTS
# ================================================================

print("\n")
print("=" * 75)
print("HELD-OUT MARS EVALUATION COMPLETE")
print("=" * 75)


print(
    "\nParticipant-level results:\n"
)


print(
    fold_df.to_string(
        index=False
    )
)


print(
    "\nOverall participant-level summary:\n"
)


print(
    overall.to_string(
        index=False
    )
)


print(
    "\nModel beats linear interpolation "
    "on MAE:"
)

print(
    f"{mae_wins}/8 participants"
)


print(
    "\nModel beats linear interpolation "
    "on RMSE:"
)

print(
    f"{rmse_wins}/8 participants"
)


# ================================================================
# 12. ZIP EVALUATION OUTPUT
# ================================================================

ZIP_BASE = (
    "/content/"
    "GravDiff_Mars_Evaluation"
)


if os.path.exists(
    ZIP_BASE + ".zip"
):

    os.remove(
        ZIP_BASE + ".zip"
    )


shutil.make_archive(
    ZIP_BASE,
    "zip",
    root_dir="/content",
    base_dir="GravDiff_Mars_Evaluation"
)


print(
    "\nEvaluation ZIP:"
)

print(
    ZIP_BASE + ".zip"
)


print(
    "\nZIP exists:"
)

print(
    os.path.exists(
        ZIP_BASE + ".zip"
    )
)


print("\n" + "=" * 75)
print("IMPORTANT")
print("=" * 75)

print(
    """
The model is now being evaluated on truly held-out Mars EMG.

Generated and real Mars samples were compared as unpaired
distributions / profiles. No row-by-row pairing was assumed.

Do NOT retrain or modify the model based on these Mars results.
"""
)


# ######################################################################
print('\n' + '='*70 + '\nSTEP 4/6: MARS EVALUATION PHASE 2\n' + '='*70)
# ######################################################################
# ================================================================
# GRAVDIFF-EMG
# HELD-OUT MARS EVALUATION — PHASE 2
#
# PARTICIPANT-LEVEL STATISTICAL COMPARISON
#
# IMPORTANT:
# This is evaluation only.
# NO model retraining or model selection occurs here.
# ================================================================

import os
import numpy as np
import pandas as pd

from scipy.stats import wilcoxon


# ================================================================
# 1. PATHS
# ================================================================

EVAL_ROOT = "/content/GravDiff_Mars_Evaluation"

FOLD_FILE = os.path.join(
    EVAL_ROOT,
    "Mars_Evaluation_By_Participant.csv"
)

SPEED_FILE = os.path.join(
    EVAL_ROOT,
    "Mars_Evaluation_By_Fold_Speed.csv"
)

CHANNEL_FILE = os.path.join(
    EVAL_ROOT,
    "Mars_Evaluation_By_Channel.csv"
)


# ================================================================
# 2. LOAD RESULTS
# ================================================================

fold_df = pd.read_csv(
    FOLD_FILE
)

speed_df = pd.read_csv(
    SPEED_FILE
)

channel_df = pd.read_csv(
    CHANNEL_FILE
)


print("Participants:", len(fold_df))

assert len(fold_df) == 8


# ================================================================
# 3. PARTICIPANT-LEVEL DIFFERENCES
#
# Positive difference:
#     diffusion is WORSE than linear
#
# Negative difference:
#     diffusion is BETTER than linear
# ================================================================

fold_df["mae_difference"] = (
    fold_df["model_mae"] -
    fold_df["linear_mae"]
)

fold_df["rmse_difference"] = (
    fold_df["model_rmse"] -
    fold_df["linear_rmse"]
)

fold_df["correlation_difference"] = (
    fold_df["model_profile_corr"] -
    fold_df["linear_profile_corr"]
)


print("\n========================================")
print("PARTICIPANT-LEVEL DIFFERENCES")
print("========================================")

print(
    fold_df[
        [
            "participant",
            "model_mae",
            "linear_mae",
            "mae_difference",
            "model_rmse",
            "linear_rmse",
            "rmse_difference",
            "model_profile_corr",
            "linear_profile_corr",
            "correlation_difference"
        ]
    ].to_string(
        index=False
    )
)


# ================================================================
# 4. WILCOXON SIGNED-RANK TEST
#
# Small n = 8, so treat statistical inference cautiously.
# ================================================================

mae_test = wilcoxon(
    fold_df["model_mae"],
    fold_df["linear_mae"],
    alternative="two-sided"
)

rmse_test = wilcoxon(
    fold_df["model_rmse"],
    fold_df["linear_rmse"],
    alternative="two-sided"
)

corr_test = wilcoxon(
    fold_df["model_profile_corr"],
    fold_df["linear_profile_corr"],
    alternative="two-sided"
)


print("\n========================================")
print("PAIRED WILCOXON TESTS")
print("========================================")

print(
    "MAE:",
    "W =",
    mae_test.statistic,
    "p =",
    mae_test.pvalue
)

print(
    "RMSE:",
    "W =",
    rmse_test.statistic,
    "p =",
    rmse_test.pvalue
)

print(
    "Profile correlation:",
    "W =",
    corr_test.statistic,
    "p =",
    corr_test.pvalue
)


# ================================================================
# 5. WIN / LOSS COUNTS
# ================================================================

mae_wins = int(
    (
        fold_df["model_mae"] <
        fold_df["linear_mae"]
    ).sum()
)

rmse_wins = int(
    (
        fold_df["model_rmse"] <
        fold_df["linear_rmse"]
    ).sum()
)

corr_wins = int(
    (
        fold_df["model_profile_corr"] >
        fold_df["linear_profile_corr"]
    ).sum()
)


print("\n========================================")
print("WIN COUNTS")
print("========================================")

print(
    "Diffusion lower MAE:",
    f"{mae_wins}/8"
)

print(
    "Diffusion lower RMSE:",
    f"{rmse_wins}/8"
)

print(
    "Diffusion higher correlation:",
    f"{corr_wins}/8"
)


# ================================================================
# 6. RELATIVE PERFORMANCE
# ================================================================

mean_model_mae = (
    fold_df["model_mae"].mean()
)

mean_linear_mae = (
    fold_df["linear_mae"].mean()
)

mean_model_rmse = (
    fold_df["model_rmse"].mean()
)

mean_linear_rmse = (
    fold_df["linear_rmse"].mean()
)


mae_relative_difference = (
    (
        mean_model_mae /
        mean_linear_mae
    ) - 1
) * 100


rmse_relative_difference = (
    (
        mean_model_rmse /
        mean_linear_rmse
    ) - 1
) * 100


print("\n========================================")
print("RELATIVE PERFORMANCE")
print("========================================")

print(
    "Diffusion MAE relative to linear:",
    f"{mae_relative_difference:.2f}%"
)

print(
    "Diffusion RMSE relative to linear:",
    f"{rmse_relative_difference:.2f}%"
)


# ================================================================
# 7. SPEED-LEVEL SUMMARY
# ================================================================

speed_summary = (
    speed_df
    .groupby("speed")
    .agg(
        n_participant_speed_cases=(
            "participant",
            "count"
        ),
        model_mae_mean=(
            "model_mae",
            "mean"
        ),
        linear_mae_mean=(
            "linear_mae",
            "mean"
        ),
        model_rmse_mean=(
            "model_rmse",
            "mean"
        ),
        linear_rmse_mean=(
            "linear_rmse",
            "mean"
        ),
        model_corr_mean=(
            "model_profile_corr",
            "mean"
        ),
        linear_corr_mean=(
            "linear_profile_corr",
            "mean"
        ),
        variability_ratio_mean=(
            "generated_to_real_sd_ratio",
            "mean"
        )
    )
    .reset_index()
)


speed_summary[
    "model_minus_linear_mae"
] = (
    speed_summary["model_mae_mean"] -
    speed_summary["linear_mae_mean"]
)


print("\n========================================")
print("RESULTS BY WALKING SPEED")
print("========================================")

print(
    speed_summary.to_string(
        index=False
    )
)


# ================================================================
# 8. CHANNEL-LEVEL SUMMARY
# ================================================================

channel_summary = (
    channel_df
    .groupby("channel_index")
    .agg(
        model_mae=(
            "model_mae",
            "mean"
        ),
        linear_mae=(
            "linear_mae",
            "mean"
        ),
        model_rmse=(
            "model_rmse",
            "mean"
        ),
        linear_rmse=(
            "linear_rmse",
            "mean"
        ),
        model_corr=(
            "model_corr",
            "mean"
        ),
        linear_corr=(
            "linear_corr",
            "mean"
        ),
        activation_wasserstein=(
            "activation_wasserstein",
            "mean"
        )
    )
    .reset_index()
)


channel_summary[
    "model_minus_linear_mae"
] = (
    channel_summary["model_mae"] -
    channel_summary["linear_mae"]
)


channel_summary = (
    channel_summary
    .sort_values(
        "model_minus_linear_mae",
        ascending=False
    )
)


print("\n========================================")
print("CHANNEL DIAGNOSTIC")
print("Largest diffusion disadvantage first")
print("========================================")

print(
    channel_summary.to_string(
        index=False
    )
)


# ================================================================
# 9. SAVE
# ================================================================

fold_df.to_csv(
    os.path.join(
        EVAL_ROOT,
        "Mars_Paired_Participant_Differences.csv"
    ),
    index=False
)


speed_summary.to_csv(
    os.path.join(
        EVAL_ROOT,
        "Mars_Evaluation_By_Speed_Summary.csv"
    ),
    index=False
)


channel_summary.to_csv(
    os.path.join(
        EVAL_ROOT,
        "Mars_Evaluation_Channel_Summary.csv"
    ),
    index=False
)


# ================================================================
# 10. FINAL
# ================================================================

print("\n========================================")
print("PHASE 2 COMPLETE")
print("========================================")

print(
    "\nNo model parameters were changed."
)

print(
    "No retraining was performed."
)


# ######################################################################
print('\n' + '='*70 + '\nSTEP 5/6: FINAL RESULTS + FIGURES\n' + '='*70)
# ######################################################################
# ================================================================
# GRAVDIFF-EMG
# FINAL RESULTS + VISUALIZATION PACKAGE
#
# Creates:
#   1. Participant MAE comparison
#   2. Participant RMSE comparison
#   3. Participant profile-correlation comparison
#   4. Generated/real variability ratio
#   5. Walking-speed comparison
#   6. Channel-level diagnostic
#   7. Real Mars vs Diffusion vs Linear profile figures
#   8. Statistical summary with Bonferroni correction
#   9. Bootstrap confidence intervals
#  10. Final CSV tables
#  11. ZIP containing all figures/tables
#
# NO TRAINING OCCURS HERE.
# ================================================================


# ================================================================
# 1. IMPORTS
# ================================================================

import os
import shutil

import numpy as np
import pandas as pd

import matplotlib.pyplot as plt

from scipy.stats import wilcoxon


# ================================================================
# 2. PATHS
# ================================================================

DATA_ROOT = "/content/GravDiff_Colab_Export"

MODEL_ROOT = (
    "/content/"
    "GravDiff_All8_GravitySpeed"
)

EVAL_ROOT = (
    "/content/"
    "GravDiff_Mars_Evaluation"
)

FINAL_ROOT = (
    "/content/"
    "GravDiff_Final_Results"
)

FIGURE_ROOT = os.path.join(
    FINAL_ROOT,
    "Figures"
)

PROFILE_ROOT = os.path.join(
    FIGURE_ROOT,
    "Participant_Profiles"
)

TABLE_ROOT = os.path.join(
    FINAL_ROOT,
    "Tables"
)


os.makedirs(
    FIGURE_ROOT,
    exist_ok=True
)

os.makedirs(
    PROFILE_ROOT,
    exist_ok=True
)

os.makedirs(
    TABLE_ROOT,
    exist_ok=True
)


# ================================================================
# 3. FOLDS
# ================================================================

FOLDS = [
    "Fold_01_Test_L_03",
    "Fold_02_Test_L_05",
    "Fold_03_Test_L_06",
    "Fold_04_Test_L_07",
    "Fold_05_Test_L_08",
    "Fold_06_Test_L_10",
    "Fold_07_Test_L_11",
    "Fold_08_Test_L_13"
]


MOON = 0.17
MARS = 0.38
EARTH = 1.00


INTERPOLATION_WEIGHT = (
    (MARS - MOON) /
    (EARTH - MOON)
)


# ================================================================
# 4. LOAD EXISTING EVALUATION RESULTS
# ================================================================

participant_df = pd.read_csv(
    os.path.join(
        EVAL_ROOT,
        "Mars_Evaluation_By_Participant.csv"
    )
)


speed_df = pd.read_csv(
    os.path.join(
        EVAL_ROOT,
        "Mars_Evaluation_By_Fold_Speed.csv"
    )
)


channel_df = pd.read_csv(
    os.path.join(
        EVAL_ROOT,
        "Mars_Evaluation_By_Channel.csv"
    )
)


assert len(
    participant_df
) == 8


print(
    "Participants loaded:",
    len(participant_df)
)


# ================================================================
# 5. LOAD CHANNEL NAMES
# ================================================================

channel_order = pd.read_csv(
    os.path.join(
        DATA_ROOT,
        FOLDS[0],
        "channel_order.csv"
    )
)


channel_name_map = dict(
    zip(
        channel_order[
            "channel_index"
        ],
        channel_order[
            "channel"
        ]
    )
)


print("\nChannel order:")

print(
    channel_order.to_string(
        index=False
    )
)


# ================================================================
# 6. PARTICIPANT DIFFERENCES
# ================================================================

participant_df[
    "mae_difference"
] = (
    participant_df[
        "model_mae"
    ]
    -
    participant_df[
        "linear_mae"
    ]
)


participant_df[
    "rmse_difference"
] = (
    participant_df[
        "model_rmse"
    ]
    -
    participant_df[
        "linear_rmse"
    ]
)


participant_df[
    "correlation_difference"
] = (
    participant_df[
        "model_profile_corr"
    ]
    -
    participant_df[
        "linear_profile_corr"
    ]
)


# ================================================================
# 7. WILCOXON TESTS
# ================================================================

mae_test = wilcoxon(
    participant_df[
        "model_mae"
    ],
    participant_df[
        "linear_mae"
    ],
    alternative="two-sided"
)


rmse_test = wilcoxon(
    participant_df[
        "model_rmse"
    ],
    participant_df[
        "linear_rmse"
    ],
    alternative="two-sided"
)


corr_test = wilcoxon(
    participant_df[
        "model_profile_corr"
    ],
    participant_df[
        "linear_profile_corr"
    ],
    alternative="two-sided"
)


raw_p_values = np.array(
    [
        mae_test.pvalue,
        rmse_test.pvalue,
        corr_test.pvalue
    ]
)


bonferroni_p = np.minimum(
    raw_p_values * 3,
    1.0
)


# ================================================================
# 8. BOOTSTRAP PARTICIPANT-LEVEL DIFFERENCE CIs
#
# Difference:
#   Error metrics:
#       model - linear
#       Positive = diffusion worse
#
#   Correlation:
#       model - linear
#       Negative = diffusion worse
# ================================================================

rng = np.random.default_rng(
    2026
)


def bootstrap_mean_ci(
    values,
    n_boot=10000
):

    values = np.asarray(
        values,
        dtype=float
    )

    n = len(
        values
    )


    boot_means = np.empty(
        n_boot
    )


    for i in range(
        n_boot
    ):

        sample = rng.choice(
            values,
            size=n,
            replace=True
        )

        boot_means[i] = (
            np.mean(
                sample
            )
        )


    lower = np.percentile(
        boot_means,
        2.5
    )

    upper = np.percentile(
        boot_means,
        97.5
    )


    return (
        float(
            np.mean(
                values
            )
        ),
        float(lower),
        float(upper)
    )


mae_diff_mean, mae_ci_low, mae_ci_high = (
    bootstrap_mean_ci(
        participant_df[
            "mae_difference"
        ]
    )
)


rmse_diff_mean, rmse_ci_low, rmse_ci_high = (
    bootstrap_mean_ci(
        participant_df[
            "rmse_difference"
        ]
    )
)


corr_diff_mean, corr_ci_low, corr_ci_high = (
    bootstrap_mean_ci(
        participant_df[
            "correlation_difference"
        ]
    )
)


# ================================================================
# 9. FINAL STATISTICAL TABLE
# ================================================================

stats_table = pd.DataFrame(
    {
        "metric": [
            "MAE",
            "RMSE",
            "Profile correlation"
        ],

        "diffusion_mean": [
            participant_df[
                "model_mae"
            ].mean(),

            participant_df[
                "model_rmse"
            ].mean(),

            participant_df[
                "model_profile_corr"
            ].mean()
        ],

        "linear_mean": [
            participant_df[
                "linear_mae"
            ].mean(),

            participant_df[
                "linear_rmse"
            ].mean(),

            participant_df[
                "linear_profile_corr"
            ].mean()
        ],

        "mean_difference_model_minus_linear": [
            mae_diff_mean,
            rmse_diff_mean,
            corr_diff_mean
        ],

        "bootstrap_95CI_low": [
            mae_ci_low,
            rmse_ci_low,
            corr_ci_low
        ],

        "bootstrap_95CI_high": [
            mae_ci_high,
            rmse_ci_high,
            corr_ci_high
        ],

        "wilcoxon_W": [
            mae_test.statistic,
            rmse_test.statistic,
            corr_test.statistic
        ],

        "raw_p": [
            mae_test.pvalue,
            rmse_test.pvalue,
            corr_test.pvalue
        ],

        "bonferroni_p": [
            bonferroni_p[0],
            bonferroni_p[1],
            bonferroni_p[2]
        ]
    }
)


stats_table.to_csv(
    os.path.join(
        TABLE_ROOT,
        "Table_Statistical_Comparison.csv"
    ),
    index=False
)


# ================================================================
# 10. PARTICIPANT MAE FIGURE
# ================================================================

participants = (
    participant_df[
        "participant"
    ].tolist()
)


x = np.arange(
    len(participants)
)


fig, ax = plt.subplots(
    figsize=(10, 5)
)


for i in range(
    len(participant_df)
):

    ax.plot(
        [
            x[i],
            x[i]
        ],
        [
            participant_df.loc[
                i,
                "model_mae"
            ],
            participant_df.loc[
                i,
                "linear_mae"
            ]
        ],
        linewidth=1
    )


ax.scatter(
    x,
    participant_df[
        "model_mae"
    ],
    label="Diffusion",
    s=55
)


ax.scatter(
    x,
    participant_df[
        "linear_mae"
    ],
    label="Linear interpolation",
    s=55
)


ax.set_xticks(
    x
)

ax.set_xticklabels(
    participants
)

ax.set_xlabel(
    "Held-out participant"
)

ax.set_ylabel(
    "Mean-profile MAE"
)

ax.set_title(
    "Held-out Mars-like EMG: Diffusion vs Linear Interpolation"
)

ax.legend()

ax.grid(
    axis="y",
    alpha=0.25
)

fig.tight_layout()


fig.savefig(
    os.path.join(
        FIGURE_ROOT,
        "Figure_1_Participant_MAE.png"
    ),
    dpi=300,
    bbox_inches="tight"
)


plt.show()


# ================================================================
# 11. PARTICIPANT RMSE FIGURE
# ================================================================

fig, ax = plt.subplots(
    figsize=(10, 5)
)


for i in range(
    len(participant_df)
):

    ax.plot(
        [
            x[i],
            x[i]
        ],
        [
            participant_df.loc[
                i,
                "model_rmse"
            ],
            participant_df.loc[
                i,
                "linear_rmse"
            ]
        ],
        linewidth=1
    )


ax.scatter(
    x,
    participant_df[
        "model_rmse"
    ],
    label="Diffusion",
    s=55
)


ax.scatter(
    x,
    participant_df[
        "linear_rmse"
    ],
    label="Linear interpolation",
    s=55
)


ax.set_xticks(
    x
)

ax.set_xticklabels(
    participants
)

ax.set_xlabel(
    "Held-out participant"
)

ax.set_ylabel(
    "Mean-profile RMSE"
)

ax.set_title(
    "Participant-Level RMSE at Unseen 0.38g"
)

ax.legend()

ax.grid(
    axis="y",
    alpha=0.25
)

fig.tight_layout()


fig.savefig(
    os.path.join(
        FIGURE_ROOT,
        "Figure_2_Participant_RMSE.png"
    ),
    dpi=300,
    bbox_inches="tight"
)


plt.show()


# ================================================================
# 12. PROFILE CORRELATION FIGURE
# ================================================================

fig, ax = plt.subplots(
    figsize=(10, 5)
)


for i in range(
    len(participant_df)
):

    ax.plot(
        [
            x[i],
            x[i]
        ],
        [
            participant_df.loc[
                i,
                "model_profile_corr"
            ],
            participant_df.loc[
                i,
                "linear_profile_corr"
            ]
        ],
        linewidth=1
    )


ax.scatter(
    x,
    participant_df[
        "model_profile_corr"
    ],
    label="Diffusion",
    s=55
)


ax.scatter(
    x,
    participant_df[
        "linear_profile_corr"
    ],
    label="Linear interpolation",
    s=55
)


ax.set_xticks(
    x
)

ax.set_xticklabels(
    participants
)

ax.set_ylim(
    0,
    1
)

ax.set_xlabel(
    "Held-out participant"
)

ax.set_ylabel(
    "Profile correlation"
)

ax.set_title(
    "Temporal Profile Similarity at Unseen 0.38g"
)

ax.legend()

ax.grid(
    axis="y",
    alpha=0.25
)

fig.tight_layout()


fig.savefig(
    os.path.join(
        FIGURE_ROOT,
        "Figure_3_Profile_Correlation.png"
    ),
    dpi=300,
    bbox_inches="tight"
)


plt.show()


# ================================================================
# 13. VARIABILITY RATIO FIGURE
# ================================================================

fig, ax = plt.subplots(
    figsize=(10, 5)
)


ax.bar(
    x,
    participant_df[
        "generated_to_real_sd_ratio"
    ]
)


ax.axhline(
    1.0,
    linestyle="--",
    linewidth=1.5,
    label="Real Mars variability"
)


ax.set_xticks(
    x
)

ax.set_xticklabels(
    participants
)

ax.set_xlabel(
    "Held-out participant"
)

ax.set_ylabel(
    "Generated SD / Real Mars SD"
)

ax.set_title(
    "Generated-to-Real Mars Variability Ratio"
)

ax.legend()

ax.grid(
    axis="y",
    alpha=0.25
)

fig.tight_layout()


fig.savefig(
    os.path.join(
        FIGURE_ROOT,
        "Figure_4_Variability_Ratio.png"
    ),
    dpi=300,
    bbox_inches="tight"
)


plt.show()


# ================================================================
# 14. WALKING-SPEED SUMMARY
# ================================================================

speed_summary = (
    speed_df
    .groupby(
        "speed"
    )
    .agg(
        cases=(
            "participant",
            "count"
        ),

        diffusion_mae=(
            "model_mae",
            "mean"
        ),

        linear_mae=(
            "linear_mae",
            "mean"
        ),

        diffusion_rmse=(
            "model_rmse",
            "mean"
        ),

        linear_rmse=(
            "linear_rmse",
            "mean"
        ),

        diffusion_corr=(
            "model_profile_corr",
            "mean"
        ),

        linear_corr=(
            "linear_profile_corr",
            "mean"
        ),

        variability_ratio=(
            "generated_to_real_sd_ratio",
            "mean"
        )
    )
    .reset_index()
)


speed_summary.to_csv(
    os.path.join(
        TABLE_ROOT,
        "Table_Speed_Results.csv"
    ),
    index=False
)


speed_positions = np.arange(
    len(
        speed_summary
    )
)


width = 0.35


fig, ax = plt.subplots(
    figsize=(8, 5)
)


ax.bar(
    speed_positions -
    width / 2,
    speed_summary[
        "diffusion_mae"
    ],
    width,
    label="Diffusion"
)


ax.bar(
    speed_positions +
    width / 2,
    speed_summary[
        "linear_mae"
    ],
    width,
    label="Linear interpolation"
)


ax.set_xticks(
    speed_positions
)


ax.set_xticklabels(
    [
        f"{value:.2f} m/s"
        for value
        in speed_summary[
            "speed"
        ]
    ]
)


ax.set_ylabel(
    "Mean-profile MAE"
)

ax.set_xlabel(
    "Walking speed"
)

ax.set_title(
    "Performance by Walking Speed"
)

ax.legend()

ax.grid(
    axis="y",
    alpha=0.25
)


fig.tight_layout()


fig.savefig(
    os.path.join(
        FIGURE_ROOT,
        "Figure_5_Performance_By_Speed.png"
    ),
    dpi=300,
    bbox_inches="tight"
)


plt.show()


# ================================================================
# 15. CHANNEL SUMMARY
# ================================================================

channel_summary = (
    channel_df
    .groupby(
        "channel_index"
    )
    .agg(
        diffusion_mae=(
            "model_mae",
            "mean"
        ),

        linear_mae=(
            "linear_mae",
            "mean"
        ),

        diffusion_rmse=(
            "model_rmse",
            "mean"
        ),

        linear_rmse=(
            "linear_rmse",
            "mean"
        ),

        diffusion_corr=(
            "model_corr",
            "mean"
        ),

        linear_corr=(
            "linear_corr",
            "mean"
        ),

        wasserstein=(
            "activation_wasserstein",
            "mean"
        )
    )
    .reset_index()
)


channel_summary[
    "channel"
] = (
    channel_summary[
        "channel_index"
    ].map(
        channel_name_map
    )
)


channel_summary[
    "mae_disadvantage"
] = (
    channel_summary[
        "diffusion_mae"
    ]
    -
    channel_summary[
        "linear_mae"
    ]
)


channel_summary = (
    channel_summary
    .sort_values(
        "mae_disadvantage",
        ascending=False
    )
    .reset_index(
        drop=True
    )
)


channel_summary.to_csv(
    os.path.join(
        TABLE_ROOT,
        "Table_Channel_Diagnostics.csv"
    ),
    index=False
)


# ================================================================
# 16. CHANNEL DISADVANTAGE FIGURE
# ================================================================

fig, ax = plt.subplots(
    figsize=(10, 6)
)


y = np.arange(
    len(
        channel_summary
    )
)


ax.barh(
    y,
    channel_summary[
        "mae_disadvantage"
    ]
)


ax.set_yticks(
    y
)


ax.set_yticklabels(
    channel_summary[
        "channel"
    ]
)


ax.axvline(
    0,
    linewidth=1
)


ax.invert_yaxis()


ax.set_xlabel(
    "Diffusion MAE − Linear MAE"
)


ax.set_title(
    "Channel-Level Diffusion Disadvantage at Unseen 0.38g"
)


ax.grid(
    axis="x",
    alpha=0.25
)


fig.tight_layout()


fig.savefig(
    os.path.join(
        FIGURE_ROOT,
        "Figure_6_Channel_MAE_Difference.png"
    ),
    dpi=300,
    bbox_inches="tight"
)


plt.show()


# ================================================================
# 17. CHANNEL MODEL VS LINEAR MAE
# ================================================================

channel_plot = (
    channel_summary
    .sort_values(
        "channel_index"
    )
)


ch_x = np.arange(
    len(
        channel_plot
    )
)


fig, ax = plt.subplots(
    figsize=(12, 6)
)


ax.bar(
    ch_x -
    width / 2,
    channel_plot[
        "diffusion_mae"
    ],
    width,
    label="Diffusion"
)


ax.bar(
    ch_x +
    width / 2,
    channel_plot[
        "linear_mae"
    ],
    width,
    label="Linear interpolation"
)


ax.set_xticks(
    ch_x
)


ax.set_xticklabels(
    channel_plot[
        "channel"
    ],
    rotation=55,
    ha="right"
)


ax.set_ylabel(
    "Mean-profile MAE"
)


ax.set_title(
    "EMG Channel-Level Performance"
)


ax.legend()


ax.grid(
    axis="y",
    alpha=0.25
)


fig.tight_layout()


fig.savefig(
    os.path.join(
        FIGURE_ROOT,
        "Figure_7_Channel_MAE.png"
    ),
    dpi=300,
    bbox_inches="tight"
)


plt.show()


# ================================================================
# 18. HELPER FOR R ARRAY LOADING
# ================================================================

def get_shape(
    shape_table,
    dataset_name
):

    row = shape_table.loc[
        shape_table[
            "dataset"
        ] == dataset_name,
        [
            "n_intervals",
            "n_channels",
            "n_points"
        ]
    ].iloc[0]


    return tuple(
        row.astype(int)
    )


# ================================================================
# 19. PARTICIPANT/SPEED PROFILE FIGURES
#
# Each figure contains all 11 channels.
#
# Lines:
#   Real held-out Mars
#   Diffusion-generated Mars
#   Linear gravity interpolation
#
# x-axis:
#   normalized td-to-td interval
#
# We deliberately DO NOT call this a gait cycle.
# ================================================================

profile_case_rows = []


for fold_number, fold_name in enumerate(
    FOLDS,
    start=1
):

    data_folder = os.path.join(
        DATA_ROOT,
        fold_name
    )


    model_folder = os.path.join(
        MODEL_ROOT,
        fold_name
    )


    shape_table = pd.read_csv(
        os.path.join(
            data_folder,
            "tensor_shapes.csv"
        )
    )


    train_shape = get_shape(
        shape_table,
        "train"
    )


    test_shape = get_shape(
        shape_table,
        "test"
    )


    # ------------------------------------------------------------
    # Training endpoints
    # ------------------------------------------------------------

    train_x = np.load(
        os.path.join(
            data_folder,
            "train_x.npy"
        )
    ).reshape(
        train_shape,
        order="F"
    )


    train_g = np.load(
        os.path.join(
            data_folder,
            "train_gravity.npy"
        )
    )


    train_meta = pd.read_csv(
        os.path.join(
            data_folder,
            "train_metadata.csv"
        )
    )


    train_speed = (
        train_meta[
            "speed"
        ].to_numpy(
            dtype=float
        )
    )


    # ------------------------------------------------------------
    # Real Mars
    # ------------------------------------------------------------

    real_mars = np.load(
        os.path.join(
            data_folder,
            "test_x.npy"
        )
    ).reshape(
        test_shape,
        order="F"
    )


    test_meta = pd.read_csv(
        os.path.join(
            data_folder,
            "test_metadata.csv"
        )
    )


    real_speed = (
        test_meta[
            "speed"
        ].to_numpy(
            dtype=float
        )
    )


    # ------------------------------------------------------------
    # Generated Mars
    # ------------------------------------------------------------

    generated_mars = np.load(
        os.path.join(
            model_folder,
            "generated_mars_normalized.npy"
        )
    )


    generated_speed = np.load(
        os.path.join(
            model_folder,
            "generated_mars_speed.npy"
        )
    )


    participant = (
        fold_name.split(
            "_Test_"
        )[1]
    )


    for speed in np.unique(
        real_speed
    ):


        real_mask = np.isclose(
            real_speed,
            speed,
            atol=1e-5
        )


        generated_mask = np.isclose(
            generated_speed,
            speed,
            atol=1e-5
        )


        moon_mask = (
            np.isclose(
                train_g,
                MOON,
                atol=1e-5
            )
            &
            np.isclose(
                train_speed,
                speed,
                atol=1e-5
            )
        )


        earth_mask = (
            np.isclose(
                train_g,
                EARTH,
                atol=1e-5
            )
            &
            np.isclose(
                train_speed,
                speed,
                atol=1e-5
            )
        )


        real_mean = np.mean(
            real_mars[
                real_mask
            ],
            axis=0
        )


        generated_mean = np.mean(
            generated_mars[
                generated_mask
            ],
            axis=0
        )


        moon_mean = np.mean(
            train_x[
                moon_mask
            ],
            axis=0
        )


        earth_mean = np.mean(
            train_x[
                earth_mask
            ],
            axis=0
        )


        linear_mean = (
            moon_mean
            +
            INTERPOLATION_WEIGHT
            *
            (
                earth_mean -
                moon_mean
            )
        )


        normalized_interval = np.linspace(
            0,
            100,
            SIGNAL_LENGTH
        )


        fig, axes = plt.subplots(
            4,
            3,
            figsize=(14, 12),
            sharex=True
        )


        axes = axes.flatten()


        for ch in range(
            N_CHANNELS
        ):


            ax = axes[ch]


            ax.plot(
                normalized_interval,
                real_mean[ch],
                label="Real Mars",
                linewidth=2
            )


            ax.plot(
                normalized_interval,
                generated_mean[ch],
                label="Diffusion",
                linewidth=1.5
            )


            ax.plot(
                normalized_interval,
                linear_mean[ch],
                label="Linear",
                linewidth=1.5,
                linestyle="--"
            )


            channel_name = (
                channel_name_map[
                    ch + 1
                ]
            )


            ax.set_title(
                channel_name,
                fontsize=9
            )


            ax.grid(
                alpha=0.2
            )


        # Hide unused subplot

        for unused_index in range(
            N_CHANNELS,
            len(axes)
        ):

            axes[
                unused_index
            ].axis(
                "off"
            )


        # Shared labels

        fig.supxlabel(
            "Normalized td-to-td interval (%)"
        )


        fig.supylabel(
            "Normalized EMG envelope"
        )


        fig.suptitle(
            (
                f"{participant} — "
                f"{speed:.2f} m/s — "
                f"Held-out 0.38g"
            ),
            fontsize=14
        )


        handles, labels = (
            axes[0].get_legend_handles_labels()
        )


        fig.legend(
            handles,
            labels,
            loc="upper center",
            ncol=3,
            bbox_to_anchor=(
                0.5,
                0.965
            )
        )


        fig.tight_layout(
            rect=[
                0,
                0,
                1,
                0.94
            ]
        )


        profile_filename = (
            f"{participant}_"
            f"{speed:.2f}ms_"
            f"Profiles.png"
        )


        profile_path = os.path.join(
            PROFILE_ROOT,
            profile_filename
        )


        fig.savefig(
            profile_path,
            dpi=300,
            bbox_inches="tight"
        )


        plt.close(
            fig
        )


        profile_case_rows.append(
            {
                "participant":
                    participant,

                "speed":
                    float(speed),

                "real_n":
                    int(
                        np.sum(
                            real_mask
                        )
                    ),

                "generated_n":
                    int(
                        np.sum(
                            generated_mask
                        )
                    ),

                "figure":
                    profile_filename
            }
        )


# ================================================================
# 20. PROFILE INDEX
# ================================================================

profile_index = pd.DataFrame(
    profile_case_rows
)


profile_index.to_csv(
    os.path.join(
        TABLE_ROOT,
        "Profile_Figure_Index.csv"
    ),
    index=False
)


# ================================================================
# 21. SAVE PARTICIPANT TABLE
# ================================================================

participant_df.to_csv(
    os.path.join(
        TABLE_ROOT,
        "Table_Participant_Results.csv"
    ),
    index=False
)


# ================================================================
# 22. COMPACT OVERALL SUMMARY
# ================================================================

model_mae = (
    participant_df[
        "model_mae"
    ].mean()
)

linear_mae = (
    participant_df[
        "linear_mae"
    ].mean()
)


model_rmse = (
    participant_df[
        "model_rmse"
    ].mean()
)

linear_rmse = (
    participant_df[
        "linear_rmse"
    ].mean()
)


model_corr = (
    participant_df[
        "model_profile_corr"
    ].mean()
)

linear_corr = (
    participant_df[
        "linear_profile_corr"
    ].mean()
)


variability_ratio = (
    participant_df[
        "generated_to_real_sd_ratio"
    ].mean()
)


mae_percent_worse = (
    (
        model_mae /
        linear_mae
    ) - 1
) * 100


rmse_percent_worse = (
    (
        model_rmse /
        linear_rmse
    ) - 1
) * 100


mae_wins = int(
    np.sum(
        participant_df[
            "model_mae"
        ]
        <
        participant_df[
            "linear_mae"
        ]
    )
)


rmse_wins = int(
    np.sum(
        participant_df[
            "model_rmse"
        ]
        <
        participant_df[
            "linear_rmse"
        ]
    )
)


corr_wins = int(
    np.sum(
        participant_df[
            "model_profile_corr"
        ]
        >
        participant_df[
            "linear_profile_corr"
        ]
    )
)


# ================================================================
# 23. CREATE RESULTS TEXT FILE
# ================================================================

results_text = f"""
GRAVDIFF-EMG — FINAL HELD-OUT MARS RESULTS
==========================================

Design
------
Participants: 8 held-out LOSO participants
Training gravity conditions: 0.17g and 1.00g
Unseen test gravity: 0.38g
Conditioning variables: gravity + walking speed
Walking speeds: 1.11 and 1.39 m/s
Channels: 11
Normalized interval points: 256

Important:
Real Mars EMG was not used during model training, validation,
early stopping, or model selection.

PRIMARY PERFORMANCE
-------------------
Diffusion MAE:
{model_mae:.6f}

Linear interpolation MAE:
{linear_mae:.6f}

Relative MAE difference:
Diffusion was {mae_percent_worse:.2f}% higher than linear interpolation.

Diffusion RMSE:
{model_rmse:.6f}

Linear interpolation RMSE:
{linear_rmse:.6f}

Relative RMSE difference:
Diffusion was {rmse_percent_worse:.2f}% higher than linear interpolation.

Diffusion profile correlation:
{model_corr:.6f}

Linear interpolation profile correlation:
{linear_corr:.6f}

Mean generated / real variability ratio:
{variability_ratio:.6f}

PARTICIPANT WIN COUNTS
----------------------
Diffusion lower MAE:
{mae_wins}/8

Diffusion lower RMSE:
{rmse_wins}/8

Diffusion higher profile correlation:
{corr_wins}/8

WILCOXON TESTS
---------------
MAE:
W = {mae_test.statistic}
Raw p = {mae_test.pvalue}
Bonferroni-adjusted p = {bonferroni_p[0]}

RMSE:
W = {rmse_test.statistic}
Raw p = {rmse_test.pvalue}
Bonferroni-adjusted p = {bonferroni_p[1]}

Profile correlation:
W = {corr_test.statistic}
Raw p = {corr_test.pvalue}
Bonferroni-adjusted p = {bonferroni_p[2]}

BOOTSTRAP 95% CI FOR MODEL - LINEAR DIFFERENCE
-----------------------------------------------
MAE difference:
Mean = {mae_diff_mean:.6f}
95% CI = [{mae_ci_low:.6f}, {mae_ci_high:.6f}]

RMSE difference:
Mean = {rmse_diff_mean:.6f}
95% CI = [{rmse_ci_low:.6f}, {rmse_ci_high:.6f}]

Profile-correlation difference:
Mean = {corr_diff_mean:.6f}
95% CI = [{corr_ci_low:.6f}, {corr_ci_high:.6f}]

INTERPRETATION
--------------
The gravity- and walking-speed-conditioned diffusion model was able
to generate finite EMG envelopes at the unseen intermediate 0.38g
condition. However, it did not outperform simple linear gravity
interpolation across held-out participants.

Linear interpolation showed lower average waveform error and higher
temporal-profile correlation. The diffusion model also generated
greater inter-interval variability than observed in the real Mars
data.

These results support feasibility of unseen-gravity generative EMG
synthesis, but do not support superiority of the present diffusion
model over deterministic interpolation for this dataset.
"""


RESULTS_TEXT_PATH = os.path.join(
    FINAL_ROOT,
    "Final_Results_Summary.txt"
)


with open(
    RESULTS_TEXT_PATH,
    "w"
) as file:

    file.write(
        results_text
    )


# ================================================================
# 24. ZIP COMPLETE FINAL PACKAGE
# ================================================================

ZIP_BASE = (
    "/content/"
    "GravDiff_Final_Results"
)


if os.path.exists(
    ZIP_BASE + ".zip"
):

    os.remove(
        ZIP_BASE + ".zip"
    )


shutil.make_archive(
    ZIP_BASE,
    "zip",
    root_dir="/content",
    base_dir="GravDiff_Final_Results"
)


# ================================================================
# 25. FINAL OUTPUT
# ================================================================

print("\n")
print("=" * 76)
print("GRAVDIFF-EMG FINAL RESULTS PACKAGE COMPLETE")
print("=" * 76)


print("\nPRIMARY RESULTS")

print(
    f"Diffusion MAE: {model_mae:.6f}"
)

print(
    f"Linear MAE:    {linear_mae:.6f}"
)

print(
    f"Diffusion MAE relative difference: "
    f"+{mae_percent_worse:.2f}%"
)


print(
    f"\nDiffusion RMSE: {model_rmse:.6f}"
)

print(
    f"Linear RMSE:    {linear_rmse:.6f}"
)

print(
    f"Diffusion RMSE relative difference: "
    f"+{rmse_percent_worse:.2f}%"
)


print(
    f"\nDiffusion correlation: "
    f"{model_corr:.6f}"
)

print(
    f"Linear correlation:    "
    f"{linear_corr:.6f}"
)


print(
    f"\nGenerated / real variability ratio: "
    f"{variability_ratio:.6f}"
)


print("\nPARTICIPANT WINS")

print(
    f"MAE: {mae_wins}/8"
)

print(
    f"RMSE: {rmse_wins}/8"
)

print(
    f"Correlation: {corr_wins}/8"
)


print("\nBONFERRONI-ADJUSTED P VALUES")

print(
    f"MAE: {bonferroni_p[0]:.6f}"
)

print(
    f"RMSE: {bonferroni_p[1]:.6f}"
)

print(
    f"Correlation: {bonferroni_p[2]:.6f}"
)


print("\nBOOTSTRAP 95% CI — MODEL MINUS LINEAR")

print(
    f"MAE: "
    f"{mae_diff_mean:.6f} "
    f"[{mae_ci_low:.6f}, "
    f"{mae_ci_high:.6f}]"
)

print(
    f"RMSE: "
    f"{rmse_diff_mean:.6f} "
    f"[{rmse_ci_low:.6f}, "
    f"{rmse_ci_high:.6f}]"
)

print(
    f"Correlation: "
    f"{corr_diff_mean:.6f} "
    f"[{corr_ci_low:.6f}, "
    f"{corr_ci_high:.6f}]"
)


print(
    "\nNumber of participant/speed profile figures:"
)

print(
    len(
        profile_index
    )
)


print(
    "\nFinal ZIP:"
)

print(
    ZIP_BASE + ".zip"
)


print(
    "\nZIP exists:"
)

print(
    os.path.exists(
        ZIP_BASE + ".zip"
    )
)


print(
    "\nZIP size MB:"
)

print(
    round(
        os.path.getsize(
            ZIP_BASE + ".zip"
        ) /
        (1024 ** 2),
        2
    )
)


print("\n" + "=" * 76)
print("FINAL ANALYSIS COMPLETE")
print("=" * 76)


print(
    "\nNo retraining or model modification "
    "was performed."
)


# ######################################################################
print('\n' + '='*70 + '\nSTEP 6/6: MASTER BACKUP\n' + '='*70)
# ######################################################################
# ================================================================
# GRAVDIFF-EMG
# CREATE MASTER BACKUP OF ALL COLAB WORK
# ================================================================

import os
import shutil
import zipfile


# ================================================================
# 1. IMPORTANT FOLDERS / FILES
# ================================================================

items_to_backup = [
    "/content/GravDiff_All8_GravitySpeed",
    "/content/GravDiff_Mars_Evaluation",
    "/content/GravDiff_Final_Results"
]


MASTER_ZIP = "/content/GravDiff_EMG_COMPLETE_BACKUP.zip"


# ================================================================
# 2. REMOVE OLD MASTER ZIP
# ================================================================

if os.path.exists(MASTER_ZIP):
    os.remove(MASTER_ZIP)


# ================================================================
# 3. VERIFY IMPORTANT ITEMS
# ================================================================

print("Checking backup contents:\n")

for item in items_to_backup:

    print(
        os.path.basename(item),
        "->",
        os.path.exists(item)
    )


# ================================================================
# 4. CREATE MASTER ZIP
# ================================================================

with zipfile.ZipFile(
    MASTER_ZIP,
    "w",
    compression=zipfile.ZIP_DEFLATED
) as z:

    for item in items_to_backup:

        if not os.path.exists(item):
            print("WARNING - missing:", item)
            continue

        if os.path.isdir(item):

            for root, dirs, files in os.walk(item):

                for file in files:

                    full_path = os.path.join(
                        root,
                        file
                    )

                    archive_name = os.path.relpath(
                        full_path,
                        "/content"
                    )

                    z.write(
                        full_path,
                        archive_name
                    )

        else:

            archive_name = os.path.basename(
                item
            )

            z.write(
                item,
                archive_name
            )


# ================================================================
# 5. VERIFY MASTER BACKUP
# ================================================================

print("\n========================================")
print("MASTER BACKUP COMPLETE")
print("========================================")

print("\nZIP exists:")
print(
    os.path.exists(
        MASTER_ZIP
    )
)

print("\nZIP size MB:")
print(
    round(
        os.path.getsize(
            MASTER_ZIP
        ) / (1024 ** 2),
        2
    )
)

print("\nZIP location:")
print(
    MASTER_ZIP
)


# ================================================================
# 6. SHOW TOP-LEVEL CONTENT
# ================================================================

with zipfile.ZipFile(
    MASTER_ZIP,
    "r"
) as z:

    names = z.namelist()

print("\nFiles inside master backup:")
print(
    len(names)
)

print("\nFirst 30 entries:")

for name in names[:30]:
    print(name)

# ================================================================
# 7. DOWNLOAD RESULTS
# ================================================================
print("\nDONE. Result files:")
for z in ["/content/GravDiff_All8_GravitySpeed_Results.zip",
          "/content/GravDiff_Mars_Evaluation.zip",
          "/content/GravDiff_Final_Results.zip"]:
    print(" ", z, "exists:", os.path.exists(z))
try:
    from google.colab import files
    for z in ["/content/GravDiff_All8_GravitySpeed_Results.zip",
              "/content/GravDiff_Mars_Evaluation.zip",
              "/content/GravDiff_Final_Results.zip"]:
        if os.path.exists(z):
            files.download(z)
except Exception as e:
    print("Automatic download did not start (", e, "). Right-click each zip in the Files panel -> Download.")
