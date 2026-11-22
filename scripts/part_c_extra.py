"""Two follow-ups to part C.

1. Where does weight palettisation break? Heavy-augmentation model, palettes of 8, 6 and 4
   bits per weight tensor, and 4 bits with one palette per group of 16 channels.
   -> results/part_c/palette_sweep.csv
2. Fine-tuning on field photos alone makes the model forget the lab (part C). Does mixing lab
   photos back in prevent it? Same run as the 20-shot model (draw 0, 15 epochs, lr 3e-4,
   batch 32) with 200 lab photos per class added from the PlantVillage training split.
   -> results/part_c/replay.csv
"""

import numpy as np
import pandas as pd
import torch
from coremltools.optimize.coreml import OpPalettizerConfig, OptimizationConfig, palettize_weights
from torch.utils.data import DataLoader

from plantlab.dedup import group_split
from plantlab.export import coreml_logits, to_coreml
from plantlab.model import Images, device, eval_transform, fit, sample_k_per_class, train_transform

from part_a import DATA, INDEX, MODELS, plantvillage_shared
from part_b import field_sets, load_model, small
from part_c import OUT, logits_torch


def main() -> None:
    pool, field = field_sets()
    pv = plantvillage_shared()
    test_mask = group_split(pv.plantvillage, pv.group, 0.2, seed=0)
    lab_test, lab_train = pv[test_mask], pv[~test_mask]
    field_dl = DataLoader(Images([str(DATA / p) for p in field.path], field.label.tolist(), eval_transform()), batch_size=32)
    lab_dl = DataLoader(Images([str(DATA / p) for p in lab_test.path], lab_test.plantvillage.map(INDEX).tolist(),
                               eval_transform()), batch_size=64, num_workers=6)
    y_field, y_lab = field.label.values, lab_test.plantvillage.map(INDEX).values

    # 1. palette sweep
    ref = logits_torch(load_model("heavy"), field_dl, device()).argmax(1)
    fp16 = to_coreml(load_model("heavy"), "fp16")
    rows = []
    for bits in (8, 6, 4):  # Core ML palettes: 1, 2, 3, 4, 6 or 8 bits
        m = palettize_weights(fp16, OptimizationConfig(global_config=OpPalettizerConfig(mode="kmeans", nbits=bits)))
        pred = np.concatenate([coreml_logits(m, x) for x, _ in field_dl]).argmax(1)
        rows.append({"palette": f"{bits}-bit, one per tensor", "field_accuracy": (pred == y_field).mean(),
                     "agreement_with_32bit": (pred == ref).mean()})
    pred = np.concatenate([coreml_logits(to_coreml(load_model("heavy"), "palette4_grouped"), x) for x, _ in field_dl]).argmax(1)
    rows.append({"palette": "4-bit, one per 16 channels", "field_accuracy": (pred == y_field).mean(),
                 "agreement_with_32bit": (pred == ref).mean()})
    pd.DataFrame(rows).to_csv(OUT / "palette_sweep.csv", index=False)
    print(pd.DataFrame(rows).round(3).to_string(index=False))

    # 2. replay
    idx = sample_k_per_class(pool.label.values, 20, seed=0)
    lab_mix = lab_train.sample(frac=1, random_state=0).groupby("plantvillage").head(200)
    items = small([str(DATA / p) for p in pool.path.values[idx]]) + [str(DATA / p) for p in lab_mix.path]
    labels = pool.label.values[idx].tolist() + lab_mix.plantvillage.map(INDEX).tolist()
    net = load_model("grouped")
    fit(net, Images(items, labels, train_transform()), epochs=15, lr=3e-4, batch_size=32, workers=0, seed=0)
    torch.save(net.state_dict(), MODELS / "fewshot20_replay.pt")
    rows = []
    for name in ("grouped", "fewshot20", "fewshot20_replay"):
        m = load_model(name)
        rows.append({"model": name, "field_accuracy": (logits_torch(m, field_dl, device()).argmax(1) == y_field).mean(),
                     "lab_accuracy": (logits_torch(m, lab_dl, device()).argmax(1) == y_lab).mean()})
    pd.DataFrame(rows).to_csv(OUT / "replay.csv", index=False)
    print(pd.DataFrame(rows).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
