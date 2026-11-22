"""Lab (PlantVillage leaf-split test) accuracy of the heavy-augmentation model, to see what
the field gain costs in the lab. Writes results/part_b/heavy_plantvillage.csv."""

import numpy as np

from plantlab.dedup import group_split
from plantlab.model import Images, eval_transform, predict

from part_a import DATA, INDEX, plantvillage_shared
from part_b import OUT, load_model

if __name__ == "__main__":
    pv = plantvillage_shared()
    test = pv[group_split(pv.plantvillage, pv.group, 0.2, seed=0)].copy()
    probs = predict(load_model("heavy"), Images([str(DATA / p) for p in test.path],
                                                test.plantvillage.map(INDEX).tolist(), eval_transform()), workers=6)
    test["label"], test["pred"] = test.plantvillage.map(INDEX), probs.argmax(1)
    test[["path", "group", "label", "pred"]].to_csv(OUT / "heavy_plantvillage.csv", index=False)
    print("heavy lab accuracy", round(float((test.pred == test.label).mean()), 4))
