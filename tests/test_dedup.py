import numpy as np
from PIL import Image, ImageEnhance

from plantlab.dedup import group_by_hash, group_split, pair_agreement, phash, random_split


def leaf(seed: int) -> Image.Image:
    """A smooth random pattern: distinct images get distant hashes."""
    rng = np.random.default_rng(seed)
    small = rng.integers(0, 255, (8, 8, 3), dtype=np.uint8)
    return Image.fromarray(small).resize((128, 128), Image.BICUBIC)


def test_near_duplicates_group_and_distinct_images_do_not():
    images, truth = [], []
    for k in range(20):
        base = leaf(k)
        for variant in (base, ImageEnhance.Brightness(base).enhance(1.15), base.rotate(2)):
            images.append(variant)
            truth.append(k)
    groups = group_by_hash([phash(im) for im in images], threshold=10)
    agree = pair_agreement(groups, truth)
    assert agree["precision"] == 1.0 and agree["recall"] >= 0.9


def test_group_by_hash_is_transitive():
    # a-b and b-c are within 2 bits, a-c is 4 bits apart: still one group
    a, b, c, far = 0b0000, 0b0011, 0b1111, (1 << 63) | (1 << 62) | (1 << 61)
    assert list(group_by_hash([a, b, c, far], threshold=2)) == [0, 0, 0, 1]


def test_group_split_keeps_groups_together_and_balances_classes():
    rng = np.random.default_rng(1)
    labels = np.repeat(["a", "b"], 500)
    groups = rng.integers(0, 120, 1000)
    test = group_split(labels, groups, test_frac=0.2, seed=0)
    for label in "ab":
        sel = labels == label
        assert 0.15 < test[sel].mean() < 0.30
        for g in np.unique(groups[sel]):
            assert len(set(test[sel & (groups == g)])) == 1


def test_random_split_is_stratified():
    labels = np.repeat(["a", "b", "c"], [100, 300, 600])
    test = random_split(len(labels), labels, 0.2)
    assert [round(test[labels == l].mean(), 2) for l in "abc"] == [0.2, 0.2, 0.2]


def test_pair_agreement():
    assert pair_agreement([0, 0, 1, 1], [0, 0, 1, 1])["precision"] == 1.0
    r = pair_agreement([0, 0, 0, 0], [0, 0, 1, 1])
    assert r["precision"] == 2 / 6 and r["recall"] == 1.0


def test_shot_blocks_keep_consecutive_shots_together():
    from plantlab.dedup import shot_blocks
    names = ["a___RS_LB 4985.JPG", "b___RS_LB 4991 1.JPG", "c___RS_LB 5001.JPG", "d___FREC_Scab 4985.JPG", "odd.jpg"]
    g = shot_blocks(names, block=50)
    assert g[0] == g[1] != g[2] and g[0] != g[3] and g[4].startswith("single:")


def test_leakage_counts_test_images_whose_leaf_is_in_train():
    from plantlab.dedup import leakage
    test = np.array([False, True, False, True, True])
    leaves = ["x", "x", "y", "z", None]
    assert leakage(test, leaves) == 0.5


def test_merge_groups_joins_across_labellings():
    from plantlab.dedup import merge_groups
    blocks = ["b1", "b1", "b2", "b3"]
    leaves = [None, "L", "L", None]
    assert list(merge_groups(blocks, leaves)) == [0, 0, 0, 1]
