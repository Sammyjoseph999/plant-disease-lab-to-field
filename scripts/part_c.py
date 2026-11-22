"""Part C: does the model survive being shrunk for a phone?

Two models: the best with no field labels (heavy augmentation) and the lab model fine-tuned
on 20 field photos per class (draw 0, same settings as part B). Each is converted to Core ML
with 16-bit, 8-bit and 4-bit (palettised) weights and scored on the PlantVillage leaf-split
test set and the clean PlantDoc test set. Latency: median of 100 single-image runs on this Mac.
Writes results/part_c/summary.csv.
"""

import platform
from pathlib import Path

import coremltools as ct
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from plantlab.dedup import group_split
from plantlab.export import coreml_logits, median_latency_ms, size_mb, to_coreml
from plantlab.model import Images, device, eval_transform, fit, sample_k_per_class, train_transform

from part_a import DATA, INDEX, MODELS, plantvillage_shared
from part_b import field_sets, load_model, small

OUT = Path(__file__).resolve().parents[1] / "results" / "part_c"


def logits_torch(net, loader, dev) -> np.ndarray:
    net.to(dev).eval()
    with torch.no_grad():
        return np.concatenate([net(x.to(dev)).float().cpu().numpy() for x, _ in loader])


def logits_coreml(model, loader) -> np.ndarray:
    return np.concatenate([coreml_logits(model, x) for x, _ in loader])


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    pool, field = field_sets()
    pv = plantvillage_shared()
    lab = pv[group_split(pv.plantvillage, pv.group, 0.2, seed=0)]
    loaders = {
        "field": DataLoader(Images([str(DATA / p) for p in field.path], field.label.tolist(), eval_transform()), batch_size=32),
        "lab": DataLoader(Images([str(DATA / p) for p in lab.path], lab.plantvillage.map(INDEX).tolist(), eval_transform()),
                          batch_size=64, num_workers=6),
    }
    truth = {"field": field.label.values, "lab": lab.plantvillage.map(INDEX).values}

    if not (MODELS / "fewshot20.pt").exists():
        idx = sample_k_per_class(pool.label.values, 20, seed=0)
        net = load_model("grouped")
        fit(net, Images(small([str(DATA / p) for p in pool.path.values[idx]]), pool.label.values[idx].tolist(),
                        train_transform()), epochs=15, lr=3e-4, batch_size=32, seed=0)
        torch.save(net.state_dict(), MODELS / "fewshot20.pt")

    x1 = torch.randn(1, 3, 224, 224)
    rows = []
    for name, label in (("heavy", "Heavy augmentation, no field labels"), ("fewshot20", "Fine-tuned on 20 field photos per class")):
        net = load_model(name).eval()
        ref = {k: logits_torch(net, dl, device()) for k, dl in loaders.items()}
        base = {"model": label, "format": "PyTorch, 32-bit", "size_mb": size_mb(MODELS / f"{name}.pt")}
        for k in loaders:
            base[f"{k}_accuracy"] = float((ref[k].argmax(1) == truth[k]).mean())
            base[f"{k}_agreement"] = 1.0
        cpu_net = net.cpu()
        with torch.no_grad():
            base["latency_ms_cpu"] = median_latency_ms(lambda: cpu_net(x1))
            mps_net, xm = load_model(name).eval().to(device()), x1.to(device())
            base["latency_ms_gpu_or_ane"] = median_latency_ms(lambda: (mps_net(xm), torch.mps.synchronize()))
        rows.append(base)
        for weights, desc in (("fp16", "Core ML, 16-bit weights"), ("int8", "Core ML, 8-bit weights"),
                              ("palette4", "Core ML, 4-bit palettised weights")):
            path = MODELS / f"{name}_{weights}.mlpackage"
            to_coreml(load_model(name), weights).save(str(path))
            row = {"model": label, "format": desc, "size_mb": size_mb(path)}
            for units, col in ((ct.ComputeUnit.CPU_ONLY, "latency_ms_cpu"), (ct.ComputeUnit.ALL, "latency_ms_gpu_or_ane")):
                ml = ct.models.MLModel(str(path), compute_units=units)
                row[col] = median_latency_ms(lambda: ml.predict({"image": x1.numpy()}))
            ml = ct.models.MLModel(str(path), compute_units=ct.ComputeUnit.ALL)
            for k, dl in loaders.items():
                out = logits_coreml(ml, dl)
                row[f"{k}_accuracy"] = float((out.argmax(1) == truth[k]).mean())
                row[f"{k}_agreement"] = float((out.argmax(1) == ref[k].argmax(1)).mean())
            rows.append(row)
            print(row)
    res = pd.DataFrame(rows)
    res["machine"] = platform.machine() + ", " + platform.mac_ver()[0]
    res.to_csv(OUT / "summary.csv", index=False)
    print(res.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
