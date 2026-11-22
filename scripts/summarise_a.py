"""Summarise part A: accuracy with intervals, crop-level and healthy/diseased accuracy,
per-class field recall and calibration. Writes results/part_a/summary.csv and per_class.csv."""

from pathlib import Path

import numpy as np
import pandas as pd

from plantlab.classes import CLASSES, crop
from plantlab.model import bootstrap_ci

OUT = Path(__file__).resolve().parents[1] / "results" / "part_a"
CROP = np.array([crop(c) for c in CLASSES])
HEALTHY = np.array(["healthy" in c for c in CLASSES])


def ece(conf: np.ndarray, correct: np.ndarray, bins: int = 10) -> float:
    """Expected calibration error: average |confidence - accuracy| over confidence bins."""
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(conf, edges) - 1, 0, bins - 1)
    return float(sum((idx == b).mean() * abs(conf[idx == b].mean() - correct[idx == b].mean())
                     for b in range(bins) if (idx == b).any()))


def unique_field(df: pd.DataFrame) -> pd.DataFrame:
    """PlantDoc with exact duplicate files dropped (same hash and label, keep the first)."""
    hashes = pd.read_csv(OUT.parents[1] / "data" / "plantdoc.csv").set_index("path").phash
    return df.assign(phash=df.path.map(hashes)).drop_duplicates(["phash", "plantdoc"])


def main() -> None:
    rows, per_class = [], []
    for split in ("random", "grouped"):
        for test in ("plantvillage", "plantdoc"):
            df = pd.read_csv(OUT / f"{split}_{test}.csv")
            if test == "plantdoc":
                df = unique_field(df)
            correct = (df.pred == df.label).values
            groups = df.group.values if test == "plantvillage" else None
            lo, hi = bootstrap_ci(correct, groups)
            rows.append({"split": split, "test": test, "images": len(df), "accuracy": correct.mean(),
                         "ci_low": lo, "ci_high": hi,
                         "crop_accuracy": (CROP[df.pred] == CROP[df.label]).mean(),
                         "healthy_vs_diseased": (HEALTHY[df.pred] == HEALTHY[df.label]).mean(),
                         "mean_confidence": df.confidence.mean(),
                         "confidence_when_wrong": df.confidence[~correct].mean(),
                         "ece": ece(df.confidence.values, correct)})
            if test == "plantdoc" and split == "grouped":
                for c, g in df.groupby("plantvillage"):
                    top = pd.Series(np.array(CLASSES)[g.pred]).value_counts()
                    per_class.append({"class": c, "images": len(g), "recall": (g.pred == g.label).mean(),
                                      "most_often_predicted": top.index[0], "share": top.iloc[0] / len(g)})
    summary = pd.DataFrame(rows)
    summary.to_csv(OUT / "summary.csv", index=False)
    pc = pd.DataFrame(per_class).sort_values("recall")
    pc.to_csv(OUT / "per_class.csv", index=False)
    pd.set_option("display.width", 200)
    print(summary.round(3).to_string(index=False))
    print(pc.round(2).to_string(index=False))
    field = unique_field(pd.read_csv(OUT / "grouped_plantdoc.csv"))
    print("chance: uniform", round(1 / len(CLASSES), 3), "| always majority class",
          round(field.label.value_counts(normalize=True).max(), 3))
    print("predicted class distribution on field photos (top 5):")
    print(pd.Series(np.array(CLASSES)[field.pred]).value_counts(normalize=True).head(5).round(3).to_string())


if __name__ == "__main__":
    main()
