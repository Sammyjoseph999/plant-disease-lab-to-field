import numpy as np
import torch
from PIL import Image

from plantlab.classes import CLASSES, PLANTDOC_TO_PLANTVILLAGE, SHARED
from plantlab.model import Images, accuracy, bootstrap_ci, build, eval_transform, fit, per_class_recall, predict


def test_class_map_is_one_to_one():
    assert len(SHARED) == 28 and len(set(SHARED.values())) == 28
    assert len(PLANTDOC_TO_PLANTVILLAGE) == 28 and CLASSES == sorted(CLASSES)


def test_training_loop_learns_two_colours_on_cpu():
    rng = np.random.default_rng(0)

    def tinted(rgb):
        noise = rng.normal(0, 25, (64, 64, 3))
        return Image.fromarray(np.clip(np.array(rgb) + noise, 0, 255).astype(np.uint8))

    imgs = [tinted((200, 60, 60)) for _ in range(16)] + [tinted((60, 200, 60)) for _ in range(16)]
    labels = [0] * 16 + [1] * 16
    data = Images(imgs, labels, eval_transform(64))
    net = torch.nn.Sequential(torch.nn.Conv2d(3, 8, 3, padding=1), torch.nn.ReLU(),
                              torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten(), torch.nn.Linear(8, 2))
    cpu = torch.device("cpu")
    hist = fit(net, data, data, epochs=8, lr=3e-3, batch_size=8, dev=cpu)
    assert hist.train_loss[-1] < hist.train_loss[0]
    probs = predict(net, data, dev=cpu)
    assert probs.shape == (32, 2) and np.allclose(probs.sum(1), 1, atol=1e-5)
    assert accuracy(probs, labels) == 1.0


def test_metrics():
    probs = np.array([[0.9, 0.1], [0.2, 0.8], [0.6, 0.4], [0.3, 0.7]])
    assert accuracy(probs, [0, 1, 1, 1]) == 0.75
    assert list(per_class_recall(probs, [0, 1, 1, 1], 2)) == [1.0, 2 / 3]


def test_grouped_bootstrap_is_wider_when_groups_are_correlated():
    correct = np.repeat([1, 0] * 10, 10)          # 20 leaves, 10 photos each, all-or-nothing
    groups = np.repeat(np.arange(20), 10)
    lo, hi = bootstrap_ci(correct)
    glo, ghi = bootstrap_ci(correct, groups)
    assert (ghi - glo) > 1.5 * (hi - lo)


def test_build_replaces_the_head():
    for arch in ("efficientnet_b0", "resnet50"):
        net = build(28, arch=arch, pretrained=False).eval()
        assert net(torch.zeros(1, 3, 224, 224)).shape == (1, 28)
