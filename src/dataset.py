import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from .config import IMG_SIZE, CLASS_TO_IDX

def get_transforms(train=True):
    # Torchvision transforms (Albumentations optional if you want CLAHE, etc.)
    if train:
        return transforms.Compose([
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=10),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5]*3, std=[0.5]*3),
        ])
    else:
        return transforms.Compose([
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5]*3, std=[0.5]*3),
        ])

def read_image_rgb(path):
    # Read with OpenCV → RGB (handles mixed jpg/png)
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(path)
    if len(img.shape) == 2:  # grayscale
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    else:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img

class BrainTumorDataset(Dataset):
    def __init__(self, df, transform=None):
        self.df = df.reset_index(drop=True)
        self.transform = transform or get_transforms(train=True)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img = read_image_rgb(row.filepath)
        # To PIL for torchvision transforms
        from PIL import Image
        img = Image.fromarray(img)
        if self.transform:
            img = self.transform(img)
        label_idx = CLASS_TO_IDX[row.label]
        return img, label_idx, row.filepath
