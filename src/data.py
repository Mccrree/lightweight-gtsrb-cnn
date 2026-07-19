"""GTSRB preprocessing and track-aware cross-validation."""

from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
import torch
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms


def train_transform(image_size: int = 48):
    return transforms.Compose([
        transforms.ColorJitter(brightness=0.4, contrast=0.4),
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
    ])


def eval_transform(image_size: int = 48):
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
    ])


def track_group(path: str | Path, class_id: int) -> str:
    stem = Path(path).stem
    if "_" not in stem:
        raise ValueError(f"Expected TRACK_FRAME filename, got {path}")
    return f"{class_id}:{stem.rsplit('_', 1)[0]}"


def grouped_kfold_loaders(train_dir, batch_size=64, fold_count=5, seed=666,
                          num_workers=0, pin_memory=False):
    train_dir = Path(train_dir)
    if not train_dir.is_dir():
        raise FileNotFoundError(train_dir)
    index_dataset = datasets.ImageFolder(str(train_dir))
    labels = np.asarray([label for _, label in index_dataset.samples])
    groups = np.asarray([track_group(path, label) for path, label in index_dataset.samples])
    splitter = StratifiedGroupKFold(n_splits=fold_count, shuffle=True, random_state=seed)
    splits = splitter.split(np.zeros(len(labels)), labels, groups)
    training_dataset = datasets.ImageFolder(str(train_dir), transform=train_transform())
    validation_dataset = datasets.ImageFolder(str(train_dir), transform=eval_transform())

    for fold, (train_idx, val_idx) in enumerate(splits, 1):
        train_groups, val_groups = set(groups[train_idx]), set(groups[val_idx])
        if train_groups & val_groups:
            raise RuntimeError(f"Track leakage detected in fold {fold}")
        options = dict(batch_size=batch_size, num_workers=num_workers,
                       pin_memory=pin_memory, persistent_workers=num_workers > 0)
        generator = torch.Generator().manual_seed(seed + fold)
        train_loader = DataLoader(Subset(training_dataset, train_idx), shuffle=True,
                                  generator=generator, **options)
        val_loader = DataLoader(Subset(validation_dataset, val_idx), shuffle=False, **options)
        summary = {
            "train_images": len(train_idx), "validation_images": len(val_idx),
            "train_tracks": len(train_groups), "validation_tracks": len(val_groups),
            "overlap_tracks": 0,
        }
        yield fold, train_loader, val_loader, len(index_dataset.classes), summary


class GTSRBTestDataset(Dataset):
    def __init__(self, image_dir, labels_csv):
        self.image_dir = Path(image_dir)
        self.rows = pd.read_csv(labels_csv, sep=";")
        if not self.image_dir.is_dir():
            raise FileNotFoundError(self.image_dir)
        if not {"Filename", "ClassId"}.issubset(self.rows.columns):
            raise ValueError("Labels CSV must contain Filename and ClassId")
        self.transform = eval_transform()

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows.iloc[index]
        path = self.image_dir / row["Filename"]
        with Image.open(path) as image:
            tensor = self.transform(image.convert("RGB"))
        return tensor, int(row["ClassId"]), str(path)

