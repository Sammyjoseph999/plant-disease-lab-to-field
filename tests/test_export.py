import sys

import numpy as np
import pytest
import torch

from plantlab.export import median_latency_ms, size_mb


def test_size_mb_counts_files_in_a_bundle(tmp_path):
    (tmp_path / "a").write_bytes(b"x" * 500_000)
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "b").write_bytes(b"x" * 250_000)
    assert size_mb(tmp_path) == pytest.approx(0.75)
    assert size_mb(tmp_path / "a") == pytest.approx(0.5)


def test_median_latency_is_positive():
    assert median_latency_ms(lambda: sum(range(1000)), warmup=1, runs=5) > 0


@pytest.mark.skipif(sys.platform != "darwin", reason="Core ML runs only on Apple platforms")
def test_coreml_matches_pytorch_on_a_small_net():
    pytest.importorskip("coremltools")
    from plantlab.export import coreml_logits, to_coreml
    from plantlab.model import build
    net = build(4, pretrained=False).eval()
    x = torch.randn(2, 3, 224, 224)
    for weights in ("fp16", "int8"):
        ml = coreml_logits(to_coreml(net, weights), x)
        assert ml.shape == (2, 4)
        assert np.abs(ml - net(x).detach().numpy()).max() < 0.5
