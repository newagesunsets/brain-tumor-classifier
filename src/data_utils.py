import os, re, random
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from .config import DATA_DIR, CLASS_TO_IDX, SEED

VALID_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

def scan_dataset(data_dir=DATA_DIR):
    rows = []
    for cls in CLASS_TO_IDX.keys():
        class_dir = Path(data_dir) / cls
        if not class_dir.exists(): 
            continue
        for p in class_dir.rglob("*"):
            if p.is_file() and p.suffix.lower() in VALID_EXT:
                rows.append({
                    "filepath": str(p.resolve()),
                    "label": cls,
                    "ext": p.suffix.lower()
                })
    df = pd.DataFrame(rows).sort_values("filepath").reset_index(drop=True)
    return df

def stratified_split(df, test_size=0.15, val_size=0.15, seed=SEED):
    # First split off test, then split train into train/val
    df_trainval, df_test = train_test_split(
        df, test_size=test_size, random_state=seed, stratify=df["label"]
    )
    # Recompute val relative to trainval
    val_rel = val_size / (1.0 - test_size)
    df_train, df_val = train_test_split(
        df_trainval, test_size=val_rel, random_state=seed, stratify=df_trainval["label"]
    )
    for name, d in [("train", df_train), ("val", df_val), ("test", df_test)]:
        d.reset_index(drop=True, inplace=True)
    return df_train, df_val, df_test

def class_counts(df):
    return df["label"].value_counts().sort_index()

def compute_class_weights(df):
    # inverse-frequency weights for CrossEntropy
    counts = df["label"].value_counts()
    total = counts.sum()
    weights = total / (len(counts) * counts)
    # map to list index order
    return [float(weights.get(k, 1.0)) for k in CLASS_TO_IDX.keys()]
