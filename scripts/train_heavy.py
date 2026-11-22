"""Part B fix 1: the part A leaf-split run with heavy augmentation (wider crops, colour
jitter, blur, grayscale). Same split, seed, epochs and learning rate as part A."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from plantlab.classes import CLASSES
from plantlab.dedup import group_split
from plantlab.model import Images, build, fit, train_transform

from part_a import DATA, INDEX, MODELS, plantvillage_shared

if __name__ == "__main__":
    pv = plantvillage_shared()
    test = group_split(pv.plantvillage, pv.group, 0.2, seed=0)
    train = pv[~test]
    net = build(len(CLASSES))
    hist = fit(net, Images([str(DATA / p) for p in train.path], train.plantvillage.map(INDEX).tolist(),
                           train_transform(heavy=True)), epochs=3, lr=3e-4, batch_size=64, workers=6, seed=0)
    torch.save(net.state_dict(), MODELS / "heavy.pt")
    print("heavy train loss by epoch", [round(x, 4) for x in hist.train_loss])
