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
        for i in perm:
            if taken >= target:
                break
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
