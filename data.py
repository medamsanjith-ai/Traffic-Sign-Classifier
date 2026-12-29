import re
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets
from torchvision.transforms import v2 as T

IMG_SIZE = 48

CLASS_NAMES = [
    "Speed 20", "Speed 30", "Speed 50", "Speed 60", "Speed 70", "Speed 80",
    "End speed 80", "Speed 100", "Speed 120", "No passing", "No passing >3.5t",
    "Right-of-way", "Priority road", "Yield", "Stop", "No vehicles",
    ">3.5t prohibited", "No entry", "General caution", "Curve left",
    "Curve right", "Double curve", "Bumpy road", "Slippery road",
    "Road narrows right", "Road work", "Traffic signals", "Pedestrians",
    "Children crossing", "Bicycles crossing", "Ice/snow", "Wild animals",
    "End all limits", "Turn right", "Turn left", "Ahead only",
    "Straight or right", "Straight or left", "Keep right", "Keep left",
    "Roundabout", "End no passing", "End no passing >3.5t",
]


def load_split(root, split):
    cache = Path(root) / f"gtsrb_{split}_{IMG_SIZE}.pt"
    if cache.exists():
        return torch.load(cache)
    ds = datasets.GTSRB(root=root, split=split, download=True)
    images, labels, tracks = [], [], []
    for path, label in ds._samples:
        img = Image.open(path).convert("RGB").resize((IMG_SIZE, IMG_SIZE))
        images.append(np.asarray(img))
        labels.append(label)
        m = re.match(r"(\d+)_\d+\.ppm", Path(path).name)
        tracks.append(label * 10000 + int(m.group(1)) if split == "train" else -1)
    data = {
        "images": torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).contiguous(),
        "labels": torch.tensor(labels),
        "tracks": torch.tensor(tracks),
    }
    torch.save(data, cache)
    return data


def split_by_track(labels, tracks, val_frac=0.12, seed=42):
    rng = np.random.default_rng(seed)
    val_tracks = []
    for c in labels.unique():
        t = tracks[labels == c].unique().numpy()
        rng.shuffle(t)
        val_tracks.extend(t[: max(1, round(val_frac * len(t)))])
    is_val = torch.isin(tracks, torch.tensor(val_tracks))
    return torch.where(~is_val)[0], torch.where(is_val)[0]


class SignDataset(Dataset):
    def __init__(self, images, labels, transform):
        self.images = images
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        return self.transform(self.images[i]), self.labels[i]


def get_transforms(mean, std, train):
    base = [T.ToDtype(torch.float32, scale=True), T.Normalize(mean, std)]
    if not train:
        return T.Compose(base)
    return T.Compose([
        T.RandomAffine(degrees=12, translate=(0.1, 0.1), scale=(0.9, 1.1), shear=5),
        T.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.3),
        *base,
    ])


def get_loaders(root="data", batch_size=128, num_workers=2):
    train = load_split(root, "train")
    test = load_split(root, "test")
    tr_idx, va_idx = split_by_track(train["labels"], train["tracks"])

    x = train["images"][tr_idx].float() / 255
    mean, std = x.mean((0, 2, 3)).tolist(), x.std((0, 2, 3)).tolist()

    train_ds = SignDataset(train["images"][tr_idx], train["labels"][tr_idx], get_transforms(mean, std, True))
    val_ds = SignDataset(train["images"][va_idx], train["labels"][va_idx], get_transforms(mean, std, False))
    test_ds = SignDataset(test["images"], test["labels"], get_transforms(mean, std, False))

    kw = dict(batch_size=batch_size, num_workers=num_workers, pin_memory=torch.cuda.is_available())
    return {
        "train": DataLoader(train_ds, shuffle=True, drop_last=True, **kw),
        "val": DataLoader(val_ds, **kw),
        "test": DataLoader(test_ds, **kw),
        "mean": mean,
        "std": std,
    }
