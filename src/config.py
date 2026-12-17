from pathlib import Path

import torch

# Determine the repository root regardless of where the code is run
ROOT_DIR = Path(__file__).resolve().parent.parent

# Raw Kaggle images directory
RAW_DIR = ROOT_DIR / "data" / "raw" / "aptos2019"

# Raw images directory used in training and testing
IMG_DIR = RAW_DIR / "train_images"

# Processed images directory used in training and testing
PROCESSED_DIR = ROOT_DIR / "data" / "processed" / "aptos2019"

# Splits directory (train/val/test csv files)
SPLITS_DIR = PROCESSED_DIR / "splits"

# Models directory
MODELS_DIR = ROOT_DIR / "models"

# Paths to models
REG_MODEL_PATH = MODELS_DIR / "effnetb0_reg.pth"
CLF_MODEL_PATH = MODELS_DIR / "effnetb0_clf.pth"

# Device
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"