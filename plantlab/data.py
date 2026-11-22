"""Index the two datasets: one row per image with its class, shared-class name and leaf id."""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from .classes import PLANTDOC_TO_PLANTVILLAGE, SHARED
from .dedup import phash

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def leaf_key(filename: str) -> str:
    """'<uuid>___FREC_Scab 3335.JPG' -> 'frec_scab 3335', the key used by the authors' leaf map."""
    stem = filename.rsplit(".", 1)[0]
    return stem.split("___", 1)[-1].lower().strip()


def leaf_id(cls: str, filename: str, leaf_map: dict[str, list[str]]) -> str | None:
    """The authors' leaf id for this image, if their map has one for this class."""
    for entry in leaf_map.get(leaf_key(filename), []):
        if entry.split(":::")[0] == cls:
            return entry
    return None


def plantvillage_index(root: Path) -> pd.DataFrame:
    root = Path(root)
    leaf_map = json.loads((root / "leaf_grouping" / "leaf-map.json").read_text())
    rows = []
    for cls_dir in sorted((root / "raw" / "color").iterdir()):
        for f in sorted(cls_dir.iterdir()):
            if f.suffix.lower() in IMAGE_SUFFIXES:
                rows.append({"path": str(f.relative_to(root.parent)), "plantvillage": cls_dir.name,
                             "shared": cls_dir.name in SHARED, "leaf": leaf_id(cls_dir.name, f.name, leaf_map)})
    return pd.DataFrame(rows)


def plantdoc_index(root: Path) -> pd.DataFrame:
    root = Path(root)
    rows = []
    for split in ("train", "test"):
        for cls_dir in sorted((root / split).iterdir()):
            for f in sorted(cls_dir.iterdir()):
                if f.suffix.lower() in IMAGE_SUFFIXES:
                    rows.append({"path": str(f.relative_to(root.parent)), "plantdoc": cls_dir.name,
                                 "plantvillage": PLANTDOC_TO_PLANTVILLAGE[cls_dir.name], "split": split})
    return pd.DataFrame(rows)


def _safe_hash(path: str) -> int | None:
    try:
        return phash(path)
    except Exception:  # unreadable or truncated file
        return None


def add_hashes(df: pd.DataFrame, data_dir: Path, workers: int = 8) -> pd.DataFrame:
    paths = [str(Path(data_dir) / p) for p in df["path"]]
    with ProcessPoolExecutor(workers) as pool:
        hashes = list(pool.map(_safe_hash, paths, chunksize=256))
    out = df.copy()
    out["phash"] = [None if h is None else f"{h:016x}" for h in hashes]
    return out
