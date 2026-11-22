import numpy as np
import torch
from PIL import Image

from plantlab.gradcam import gradcam
from plantlab.model import build, combine_views, embed, sample_k_per_class, tile_views, Images, eval_transform


def test_tile_views_shape():
    views = tile_views(Image.new("RGB", (400, 300)), size=64)
    assert views.shape == (5, 3, 64, 64)


def test_combine_views():
    p = np.array([[[0.6, 0.4], [0.1, 0.9], [0.5, 0.5], [0.5, 0.5], [0.5, 0.5]]])
    assert np.allclose(combine_views(p, "mean"), [[0.44, 0.56]])
    assert np.allclose(combine_views(p, "confident"), [[0.1, 0.9]])


def test_sample_k_per_class():
    labels = [0] * 10 + [1] * 3
    idx = sample_k_per_class(labels, 5, seed=1)
    assert sorted(np.bincount(np.asarray(labels)[idx])) == [3, 5]


def test_gradcam_and_embed_on_untrained_net():
    net = build(3, pretrained=False).cpu()
    cam, target = gradcam(net, torch.randn(3, 96, 96))
    assert cam.shape == (96, 96) and 0 <= cam.min() and cam.max() <= 1 and 0 <= target < 3
    feats = embed(net, Images([Image.new("RGB", (64, 64))] * 2, [0, 0], eval_transform(64)), dev=torch.device("cpu"))
    assert feats.shape == (2, 1280)
    assert net.classifier[1].out_features == 3   # head restored
