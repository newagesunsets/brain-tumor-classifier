import os
from pathlib import Path

# Paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "brain_tumor_dataset"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
FIG_DIR = OUTPUTS_DIR / "figures"
METRICS_DIR = OUTPUTS_DIR / "metrics"

# Create dirs if missing
for _p in [MODELS_DIR, OUTPUTS_DIR, FIG_DIR, METRICS_DIR]:
    _p.mkdir(parents=True, exist_ok=True)

# Classes (folder names)
CLASSES = ["glioma", "meningioma", "pituitary", "no_tumor"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}

# Image & training
IMG_SIZE = 224
BATCH_SIZE = 32
NUM_EPOCHS = 30
LR = 3e-4
WEIGHT_DECAY = 1e-4
SEED = 42
VAL_SPLIT = 0.15
TEST_SPLIT = 0.15
NUM_WORKERS = 4  # adjust if needed

# Augmentations
AUG_ROT_DEG = 10
AUG_HFLIP_P = 0.5
AUG_BRIGHTNESS = 0.1
AUG_CONTRAST = 0.1

# Early stopping / checkpoints
PATIENCE = 5
BEST_CKPT_PATH = MODELS_DIR / "best_model.pt"
ONNX_PATH = MODELS_DIR / "model.onnx"
