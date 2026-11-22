"""Part A: train on PlantVillage under a random split and a grouped split, then test each
model on its own PlantVillage test images and on PlantDoc field photos.

Settings are fixed in advance (no tuning on any test set): EfficientNet-B0 from ImageNet
weights, 3 epochs, AdamW lr 3e-4, batch 64, light augmentation, seed 0.
Writes results/part_a/<split>_{plantvillage,plantdoc}.csv with one row per test image.
"""

import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from plantlab.classes import CLASSES
from plantlab.dedup import group_split, leaf_or_block, random_split
from plantlab.model import Images, build, eval_transform, fit, predict, train_transform

ROOT = Path(__file__).resolve().parents[1]
DATA, OUT, MODELS = ROOT / "data", ROOT / "results" / "part_a", ROOT / "models"
INDEX = {c: i for i, c in enumerate(CLASSES)}


def plantvillage_shared() -> pd.DataFrame:
    pv = pd.read_csv(DATA / "plantvillage.csv")
    pv = pv[pv.shared].reset_index(drop=True)
    pv["group"] = leaf_or_block(pv.plantvillage, pv.path.str.split("/").str[-1], pv.leaf)
    return pv


def save(df: pd.DataFrame, probs: np.ndarray, name: str) -> None:
    out = df[[c for c in ("path", "plantvillage", "plantdoc", "split", "group", "leaf") if c in df]].copy()
    out["label"] = df.plantvillage.map(INDEX).values
    out["pred"] = probs.argmax(1)
    out["confidence"] = probs.max(1)
    out.to_csv(OUT / f"{name}.csv", index=False)
    np.save(OUT / f"{name}_probs.npy", probs.astype(np.float16))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(exist_ok=True)
    pv = plantvillage_shared()
    field = pd.read_csv(DATA / "plantdoc.csv")
    paths = lambda df: [str(DATA / p) for p in df.path]
    labels = lambda df: df.plantvillage.map(INDEX).tolist()
    splits = {"random": random_split(len(pv), pv.plantvillage, 0.2, seed=0),
              "grouped": group_split(pv.plantvillage, pv.group, 0.2, seed=0)}
    for name, test in splits.items():
        train, lab_test = pv[~test], pv[test]
        t0 = time.time()
        net = build(len(CLASSES))
        hist = fit(net, Images(paths(train), labels(train), train_transform()), epochs=3, lr=3e-4,
                   batch_size=64, workers=6, seed=0)
        torch.save(net.state_dict(), MODELS / f"{name}.pt")
        for test_name, df in (("plantvillage", lab_test), ("plantdoc", field)):
            probs = predict(net, Images(paths(df), labels(df), eval_transform()), workers=6)
            save(df, probs, f"{name}_{test_name}")
            print(name, test_name, len(df), "accuracy", round(float((probs.argmax(1) == np.array(labels(df))).mean()), 4))
        print(name, "train loss by epoch", [round(x, 4) for x in hist.train_loss], f"{(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
