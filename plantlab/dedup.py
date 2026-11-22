"""Near-duplicate groups and leakage-free splits.

PlantVillage photographed most leaves several times. A random split puts photos of the
same leaf on both sides, so test accuracy partly measures recall of leaves already seen.
Here images are grouped by perceptual hash (pHash, 64 bits) and joined when their hashes
differ in at most `threshold` bits; whole groups then go to one side of the split.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np
from PIL import Image


def phash(path_or_image, hash_size: int = 8) -> int:
    """64-bit perceptual hash as a Python int."""
    import imagehash

    img = path_or_image if isinstance(path_or_image, Image.Image) else Image.open(path_or_image)
    bits = imagehash.phash(img.convert("RGB"), hash_size=hash_size).hash.flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def _popcount(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.uint64)
    count = np.zeros(x.shape, dtype=np.uint8)
    for shift in range(0, 64, 8):
        count += _BYTE_POP[((x >> np.uint64(shift)) & np.uint64(0xFF)).astype(np.uint8)]
    return count


_BYTE_POP = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def group_by_hash(hashes: Sequence[int], threshold: int = 6, chunk: int = 2048) -> np.ndarray:
    """Connected components of the graph joining hashes within `threshold` bits.

    Returns a group id per input (0..n_groups-1, in order of first appearance).
    Pairwise comparison in chunks: fine for the ~5,000 images of one class.
    """
    h = np.asarray([int(x) for x in hashes], dtype=np.uint64)
    n = len(h)
    parent = np.arange(n)

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for start in range(0, n, chunk):
        block = h[start:start + chunk]
        dist = _popcount(block[:, None] ^ h[None, :])
        rows, cols = np.nonzero(dist <= threshold)
        for r, c in zip(rows + start, cols):
            if c > r:
                a, b = find(r), find(c)
                if a != b:
                    parent[max(a, b)] = min(a, b)

    roots = np.array([find(i) for i in range(n)])
    _, first = np.unique(roots, return_index=True)
    order = {root: k for k, root in enumerate(roots[np.sort(first)])}
    return np.array([order[r] for r in roots])


def group_split(labels: Sequence[str], groups: Sequence, test_frac: float = 0.2,
                seed: int = 0) -> np.ndarray:
    """Boolean mask, True = test. Whole groups go to one side, about `test_frac` of
    each class's images go to test. Groups are keyed by (label, group)."""
    labels = np.asarray(labels)
    keys = np.array([f"{l}\x00{g}" for l, g in zip(labels, groups)])
    rng = np.random.default_rng(seed)
    test = np.zeros(len(labels), dtype=bool)
    for label in np.unique(labels):
        in_class = labels == label
        uniq, counts = np.unique(keys[in_class], return_counts=True)
        perm = rng.permutation(len(uniq))
        target, taken, chosen = test_frac * in_class.sum(), 0, []
        for i in perm:  # take a group only if it brings the class closer to its target
            if abs(taken + counts[i] - target) < abs(taken - target):
                chosen.append(uniq[i])
                taken += counts[i]
        test |= in_class & np.isin(keys, chosen)
    return test


def random_split(n: int, labels: Sequence[str], test_frac: float = 0.2, seed: int = 0) -> np.ndarray:
    """Stratified random split, the usual (leaky) choice, for comparison."""
    return group_split(labels, np.arange(n), test_frac, seed)


def pair_agreement(pred: Iterable, true: Iterable) -> dict[str, float]:
    """How well predicted groups match reference groups, counted over pairs of images:
    precision = share of predicted same-group pairs that are truly the same leaf,
    recall = share of true same-leaf pairs that were grouped."""
    pred, true = np.asarray(list(pred)), np.asarray(list(true))

    def same_pairs(g: np.ndarray) -> float:
        _, c = np.unique(g, return_counts=True)
        return float((c * (c - 1) // 2).sum())

    joint = np.array([f"{a}\x00{b}" for a, b in zip(pred, true)])
    both, p, t = same_pairs(joint), same_pairs(pred), same_pairs(true)
    return {"precision": both / p if p else 1.0, "recall": both / t if t else 1.0,
            "pred_pairs": p, "true_pairs": t}


def shot_blocks(filenames: Sequence[str], block: int = 50) -> np.ndarray:
    """Group PlantVillage photos by camera sequence: '<uuid>___RS_LB 4985.JPG' has
    series 'RS_LB' and shot number 4985. Photos of one leaf are consecutive shots, so
    shots in the same run of `block` numbers share a group. A leaf can only be split
    where it straddles a block edge. Names without a shot number form their own group."""
    import re

    out = []
    for name in filenames:
        stem = str(name).rsplit(".", 1)[0].split("___", 1)[-1]
        m = re.match(r"^(.*?\D)\s*(\d+)(?:\D.*)?$", stem)  # first number after the series name;
        # copies like 'RS_HL 5629 1' keep shot 5629
        out.append(f"{m.group(1).strip().lower()}#{int(m.group(2)) // block}" if m else f"single:{stem}")
    return np.asarray(out)


def leakage(test: np.ndarray, groups: Sequence) -> float:
    """Share of test images whose group (e.g. the same leaf) also has an image in train.
    Images without a group (None/NaN) are ignored."""
    groups = np.asarray(groups, dtype=object)
    known = np.array([g is not None and g == g for g in groups])
    train_groups = set(groups[known & ~test])
    sel = known & test
    return float(np.mean([g in train_groups for g in groups[sel]])) if sel.any() else 0.0


def merge_groups(*labelings: Sequence) -> np.ndarray:
    """Connected components when images sharing a label in ANY labelling are joined.
    Missing labels (None/NaN) join nothing."""
    n = len(labelings[0])
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for labels in labelings:
        first: dict = {}
        for i, g in enumerate(labels):
            if g is None or g != g:
                continue
            if g in first:
                a, b = find(i), find(first[g])
                if a != b:
                    parent[max(a, b)] = min(a, b)
            else:
                first[g] = i
    roots = [find(i) for i in range(n)]
    ids: dict = {}
    return np.array([ids.setdefault(r, len(ids)) for r in roots])


def leaf_or_block(classes: Sequence[str], filenames: Sequence[str], leaves: Sequence, block: int = 100) -> np.ndarray:
    """Split groups for PlantVillage: the authors' leaf id where their map has one, otherwise
    the class's run of `block` consecutive shots. (Joining the two chains whole classes
    together, because some leaf ids span shots far apart.)"""
    blocks = shot_blocks(filenames, block)
    return np.array([leaf if isinstance(leaf, str) else f"{c}|{b}"
                     for c, b, leaf in zip(classes, blocks, leaves)])
