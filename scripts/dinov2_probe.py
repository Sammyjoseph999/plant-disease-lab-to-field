"""Part B addition: a linear probe on frozen DINOv2-small features (self-supervised, no labels
in pre-training), with exactly the protocol of the other probes in scripts/part_b.py: 300
PlantVillage training images per class for the lab-only probe, k = 5, 10, 20 field photos per
class (3 draws) otherwise, scored on the same clean field test set with the same preprocessing.
Writes results/part_b/dinov2_runs.csv.
"""

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader
from transformers import AutoModel

from plantlab.classes import CLASSES
from plantlab.dedup import group_split
from plantlab.model import Images, device, eval_transform, sample_k_per_class

from part_a import DATA, INDEX, plantvillage_shared
from part_b import OUT, field_sets, small

MODEL = "facebook/dinov2-small"   # Apache 2.0; weights loaded as safetensors, no remote code


@torch.no_grad()
def features(net, data, workers: int = 0) -> np.ndarray:
    dev = device()
    net.to(dev).eval()
    return torch.cat([net(pixel_values=x.to(dev)).pooler_output.cpu()
                      for x, _ in DataLoader(data, batch_size=64, num_workers=workers)]).numpy()


def probe(train_x, train_y, test_x):
    sc = StandardScaler().fit(train_x)
    m = LogisticRegression(C=0.5, max_iter=3000).fit(sc.transform(train_x), train_y)
    return m.classes_[m.predict_proba(sc.transform(test_x)).argmax(1)]


def main() -> None:
    net = AutoModel.from_pretrained(MODEL, use_safetensors=True)
    pool, test = field_sets()
    pv = plantvillage_shared()
    pv_train = pv[~group_split(pv.plantvillage, pv.group, 0.2, seed=0)]
    pv_train = pv_train.sample(frac=1, random_state=0).groupby("plantvillage").head(300)
    f_pv = features(net, Images([str(DATA / p) for p in pv_train.path], pv_train.plantvillage.map(INDEX).tolist(),
                                eval_transform()), workers=6)
    f_pool = features(net, Images(small([str(DATA / p) for p in pool.path]), pool.label.tolist(), eval_transform()))
    f_test = features(net, Images(small([str(DATA / p) for p in test.path]), test.label.tolist(), eval_transform()))
    y_test = test.label.values
    rows = [{"method": "Linear probe on frozen DINOv2-small features", "field_labels_per_class": 0, "seed": 0,
             "accuracy": float((probe(f_pv, pv_train.plantvillage.map(INDEX), f_test) == y_test).mean())}]
    for k in (5, 10, 20):
        for seed in range(3):
            idx = sample_k_per_class(pool.label.values, k, seed)
            rows.append({"method": "Linear probe on frozen DINOv2-small features", "field_labels_per_class": k,
                         "seed": seed, "accuracy": float((probe(f_pool[idx], pool.label.values[idx], f_test) == y_test).mean())})
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "dinov2_runs.csv", index=False)
    print(res.groupby("field_labels_per_class").accuracy.agg(["mean", "min", "max"]).round(3))


if __name__ == "__main__":
    main()
