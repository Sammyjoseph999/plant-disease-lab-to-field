"""Part B: can anything close the lab-to-field gap? All scored on the same clean PlantDoc
test set (PlantDoc's test images minus those within 4 hash bits of a PlantDoc training image).

1. Heavy augmentation (model from scripts/train_heavy.py).
2. Cropping at test time: whole image plus four quarter crops, averaged or most confident.
3. A linear probe on frozen ImageNet features, trained on PlantVillage only.
4. A few labelled field photos: k = 5, 10, 20 per class from PlantDoc's training set, 3 draws
   each, used (a) to fine-tune the PlantVillage model, (b) to fine-tune straight from
   ImageNet, (c) to fit a linear probe on frozen PlantVillage-model or ImageNet features.
Settings fixed in advance: fine-tuning 15 epochs, AdamW lr 3e-4, batch 32, light augmentation.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from plantlab.classes import CLASSES
from plantlab.dedup import _popcount, group_split
from plantlab.model import (Images, Tiles, build, combine_views, embed, eval_transform, fit, predict,
                            predict_tiles, sample_k_per_class, train_transform)

from part_a import DATA, INDEX, MODELS, plantvillage_shared

OUT = Path(__file__).resolve().parents[1] / "results" / "part_b"


def load_model(name: str):
    net = build(len(CLASSES), pretrained=False)
    net.load_state_dict(torch.load(MODELS / f"{name}.pt", map_location="cpu"))
    return net


def field_sets() -> tuple[pd.DataFrame, pd.DataFrame]:
    field = pd.read_csv(DATA / "plantdoc.csv")
    field["label"] = field.plantvillage.map(INDEX)
    h = np.array([int(x, 16) for x in field.phash], dtype=np.uint64)
    train, test = field[field.split == "train"], field[field.split == "test"]
    near = (_popcount(h[test.index][:, None] ^ h[train.index][None, :]) <= 4).any(1)
    return train.reset_index(drop=True), test[~near].reset_index(drop=True)


def small(paths) -> list[Image.Image]:
    """Field photos can be several megapixels: decode once, keep a 288 px copy in memory."""
    out = []
    for p in paths:
        img = Image.open(p).convert("RGB")
        img.thumbnail((288 * 4, 288 * 4))
        scale = 288 / min(img.size)
        out.append(img.resize((max(288, round(img.width * scale)), max(288, round(img.height * scale)))))
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    pool, test = field_sets()
    print(f"field training pool {len(pool)}, clean field test {len(test)}")
    test_paths = [str(DATA / p) for p in test.path]
    test_imgs, pool_imgs = small(test_paths), small([str(DATA / p) for p in pool.path])
    y_test = test.label.values
    test_ds = Images(test_imgs, y_test.tolist(), eval_transform())
    acc = lambda probs: float((probs.argmax(1) == y_test).mean())
    preds = {}

    # 1-2. part A model and heavy augmentation, whole image and crops
    for name in ("grouped", "heavy"):
        net = load_model(name)
        tiles = predict_tiles(net, Tiles(test_paths, y_test.tolist()))
        for view, probs in (("whole image", tiles[:, 0]), ("crops, averaged", combine_views(tiles, "mean")),
                            ("crops, most confident", combine_views(tiles, "confident"))):
            preds[f"{name} | {view}"] = probs
            rows.append({"method": f"{'Part A model' if name == 'grouped' else 'Heavy augmentation'}, {view}",
                         "field_labels_per_class": 0, "seed": 0, "accuracy": acc(probs)})

    # 3-4c. frozen features
    pv = plantvillage_shared()
    pv_train = pv[~group_split(pv.plantvillage, pv.group, 0.2, seed=0)]
    pv_train = pv_train.sample(frac=1, random_state=0).groupby("plantvillage").head(300)  # 300 per class
    pv_ds = Images([str(DATA / p) for p in pv_train.path], pv_train.plantvillage.map(INDEX).tolist(), eval_transform())
    pool_ds = Images(pool_imgs, pool.label.tolist(), eval_transform())
    for backbone, net in (("ImageNet", build(len(CLASSES))), ("PlantVillage model", load_model("grouped"))):
        f_pv, f_pool, f_test = embed(net, pv_ds, workers=6), embed(net, pool_ds), embed(net, test_ds)
        scaler = StandardScaler().fit(f_pv)
        probe = LogisticRegression(C=0.5, max_iter=3000).fit(scaler.transform(f_pv), pv_train.plantvillage.map(INDEX))
        rows.append({"method": f"Linear probe on frozen {backbone} features", "field_labels_per_class": 0,
                     "seed": 0, "accuracy": float((probe.predict(scaler.transform(f_test)) == y_test).mean())})
        for k in (5, 10, 20):
            for seed in range(3):
                idx = sample_k_per_class(pool.label.values, k, seed)
                sc = StandardScaler().fit(f_pool[idx])
                probe = LogisticRegression(C=0.5, max_iter=3000).fit(sc.transform(f_pool[idx]), pool.label.values[idx])
                pred = probe.classes_[probe.predict_proba(sc.transform(f_test)).argmax(1)]
                rows.append({"method": f"Linear probe on frozen {backbone} features", "field_labels_per_class": k,
                             "seed": seed, "accuracy": float((pred == y_test).mean())})
        print(backbone, "probes done")

    # 4a-b. fine-tuning on k field photos per class
    for k in (5, 10, 20):
        for seed in range(3):
            idx = sample_k_per_class(pool.label.values, k, seed)
            ds = Images([pool_imgs[i] for i in idx], pool.label.values[idx].tolist(), train_transform())
            for start, net in (("PlantVillage model", load_model("grouped")), ("ImageNet", build(len(CLASSES)))):
                fit(net, ds, epochs=15, lr=3e-4, batch_size=32, seed=seed)
                probs = predict(net, test_ds)
                if seed == 0:
                    preds[f"finetune {start} | k={k}"] = probs
                rows.append({"method": f"Fine-tune from {start}", "field_labels_per_class": k, "seed": seed,
                             "accuracy": acc(probs)})
            print("fine-tune", k, seed, rows[-2]["accuracy"], rows[-1]["accuracy"])

    res = pd.DataFrame(rows)
    res.to_csv(OUT / "runs.csv", index=False)
    test[["path", "plantvillage", "label"]].to_csv(OUT / "field_test.csv", index=False)
    np.savez_compressed(OUT / "field_test_probs.npz", **{k.replace(" ", "_").replace("|", ""): v.astype(np.float16)
                                                        for k, v in preds.items()})
    print(res.groupby(["method", "field_labels_per_class"]).accuracy.agg(["mean", "min", "max"]).round(3).to_string())


if __name__ == "__main__":
    main()
