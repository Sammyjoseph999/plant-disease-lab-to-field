"""Fine-tuning and evaluation. Kept small so the notebook and scripts share one code path."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def eval_transform(size: int = 224):
    return transforms.Compose([transforms.Resize(int(size * 256 / 224)), transforms.CenterCrop(size),
                               transforms.ToTensor(), transforms.Normalize(MEAN, STD)])


def train_transform(size: int = 224, heavy: bool = False):
    steps = [transforms.RandomResizedCrop(size, scale=(0.25 if heavy else 0.6, 1.0)),
             transforms.RandomHorizontalFlip(), transforms.RandomVerticalFlip()]
    if heavy:  # push lab photos towards field conditions: light, blur, colour casts
        steps += [transforms.ColorJitter(0.4, 0.4, 0.4, 0.05),
                  transforms.RandomApply([transforms.GaussianBlur(9, (0.1, 3.0))], p=0.3),
                  transforms.RandomGrayscale(0.05)]
    return transforms.Compose(steps + [transforms.ToTensor(), transforms.Normalize(MEAN, STD)])


class Images(Dataset):
    def __init__(self, paths: Sequence, labels: Sequence[int], transform):
        self.paths, self.labels, self.transform = list(paths), list(labels), transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i):
        item = self.paths[i]
        img = item if isinstance(item, Image.Image) else Image.open(item)
        return self.transform(img.convert("RGB")), self.labels[i]


def build(num_classes: int, arch: str = "efficientnet_b0", pretrained: bool = True) -> nn.Module:
    if arch == "efficientnet_b0":
        net = models.efficientnet_b0(weights="IMAGENET1K_V1" if pretrained else None)
        net.classifier[1] = nn.Linear(net.classifier[1].in_features, num_classes)
    elif arch == "resnet50":
        net = models.resnet50(weights="IMAGENET1K_V2" if pretrained else None)
        net.fc = nn.Linear(net.fc.in_features, num_classes)
    else:
        raise ValueError(f"unknown arch {arch!r}")
    return net


@dataclass
class History:
    train_loss: list[float]
    valid_acc: list[float]


def fit(net: nn.Module, train: Dataset, valid: Dataset | None = None, epochs: int = 3, lr: float = 1e-3,
        batch_size: int = 64, workers: int = 0, dev: torch.device | None = None, seed: int = 0) -> History:
    """AdamW with cosine decay; all layers trained. Returns per-epoch history."""
    torch.manual_seed(seed)
    dev = dev or device()
    net.to(dev)
    loader = DataLoader(train, batch_size=batch_size, shuffle=True, num_workers=workers)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs * len(loader)))
    loss_fn, hist = nn.CrossEntropyLoss(), History([], [])
    for _ in range(epochs):
        net.train()
        total, n = 0.0, 0
        for x, y in loader:
            x, y = x.to(dev), torch.as_tensor(y).to(dev)
            opt.zero_grad()
            loss = loss_fn(net(x), y)
            loss.backward()
            opt.step()
            sched.step()
            total, n = total + loss.item() * len(y), n + len(y)
        hist.train_loss.append(total / max(n, 1))
        if valid is not None:
            hist.valid_acc.append(accuracy(predict(net, valid, dev=dev), valid.labels))
    return hist


@torch.no_grad()
def predict(net: nn.Module, data: Dataset, batch_size: int = 128, workers: int = 0,
            dev: torch.device | None = None) -> np.ndarray:
    """Class probabilities, shape (n, classes)."""
    dev = dev or device()
    net.to(dev).eval()
    out = [torch.softmax(net(x.to(dev)), 1).cpu() for x, _ in DataLoader(data, batch_size=batch_size,
                                                                          num_workers=workers)]
    return torch.cat(out).numpy()


def accuracy(probs: np.ndarray, labels: Sequence[int]) -> float:
    return float((np.asarray(probs).argmax(1) == np.asarray(labels)).mean())


def per_class_recall(probs: np.ndarray, labels: Sequence[int], n_classes: int) -> np.ndarray:
    pred, labels = np.asarray(probs).argmax(1), np.asarray(labels)
    return np.array([(pred[labels == c] == c).mean() if (labels == c).any() else np.nan
                     for c in range(n_classes)])


def bootstrap_ci(correct: Sequence[bool], groups: Sequence | None = None, n: int = 2000,
                 seed: int = 0) -> tuple[float, float]:
    """95% interval for accuracy. With `groups`, resample whole groups (leaves) so
    correlated photos of one leaf don't narrow the interval."""
    rng = np.random.default_rng(seed)
    correct = np.asarray(correct, dtype=float)
    if groups is None:
        stats = [correct[rng.integers(0, len(correct), len(correct))].mean() for _ in range(n)]
    else:
        groups = np.asarray(groups)
        uniq, inv = np.unique(groups, return_inverse=True)
        sums, counts = np.bincount(inv, correct), np.bincount(inv)
        stats = []
        for _ in range(n):
            pick = rng.integers(0, len(uniq), len(uniq))
            stats.append(sums[pick].sum() / counts[pick].sum())
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return float(lo), float(hi)


def tile_views(img: Image.Image, size: int = 224) -> torch.Tensor:
    """The whole image plus its four overlapping quarter crops (each 60% of width and height),
    all resized to `size`. Field photos often show many leaves; a crop can isolate one."""
    img = img.convert("RGB")
    w, h = img.size
    cw, ch = int(w * 0.6), int(h * 0.6)
    boxes = [(0, 0, w, h)] + [(x, y, x + cw, y + ch) for x in (0, w - cw) for y in (0, h - ch)]
    tf = transforms.Compose([transforms.Resize((size, size)), transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
    return torch.stack([tf(img.crop(b)) for b in boxes])


class Tiles(Dataset):
    def __init__(self, paths: Sequence, labels: Sequence[int]):
        self.paths, self.labels = list(paths), list(labels)

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i):
        return tile_views(Image.open(self.paths[i])), self.labels[i]


@torch.no_grad()
def predict_tiles(net: nn.Module, data: Tiles, dev: torch.device | None = None) -> np.ndarray:
    """Probabilities per view, shape (n, 5, classes): view 0 is the whole image."""
    dev = dev or device()
    net.to(dev).eval()
    out = []
    for views, _ in DataLoader(data, batch_size=16):
        b, v = views.shape[:2]
        out.append(torch.softmax(net(views.flatten(0, 1).to(dev)), 1).cpu().view(b, v, -1))
    return torch.cat(out).numpy()


def combine_views(probs: np.ndarray, how: str = "mean") -> np.ndarray:
    """'mean' averages the five views; 'confident' keeps the single most confident view."""
    if how == "mean":
        return probs.mean(1)
    best = probs.max(2).argmax(1)
    return probs[np.arange(len(probs)), best]


@torch.no_grad()
def embed(net: nn.Module, data: Dataset, batch_size: int = 128, workers: int = 0,
          dev: torch.device | None = None) -> np.ndarray:
    """Penultimate-layer features (the input to the final linear layer)."""
    dev = dev or device()
    head = net.classifier if hasattr(net, "classifier") else net.fc
    if hasattr(net, "classifier"):
        net.classifier = nn.Identity()
    else:
        net.fc = nn.Identity()
    try:
        net.to(dev).eval()
        return torch.cat([net(x.to(dev)).cpu() for x, _ in DataLoader(data, batch_size=batch_size,
                                                                      num_workers=workers)]).numpy()
    finally:
        if hasattr(net, "classifier"):
            net.classifier = head
        else:
            net.fc = head


def sample_k_per_class(labels: Sequence[int], k: int, seed: int = 0) -> np.ndarray:
    """Indices of up to k examples of each class (all of them if a class has fewer)."""
    labels = np.asarray(labels)
    rng = np.random.default_rng(seed)
    picks = [rng.permutation(np.flatnonzero(labels == c))[:k] for c in np.unique(labels)]
    return np.sort(np.concatenate(picks))
