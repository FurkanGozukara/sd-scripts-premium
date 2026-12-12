"""--vram_limit_fraction (kohya-ss sd-scripts a843a90): the training devices' per-process memory fraction."""

import pytest
import torch

from library import device_utils


def test_no_limit_does_nothing():
    assert device_utils.set_vram_limit_fraction(None, ["cuda:0"]) == []


@pytest.mark.parametrize("fraction", [0.0, -0.5, 1.5])
def test_out_of_range_is_refused(fraction):
    with pytest.raises(ValueError):
        device_utils.set_vram_limit_fraction(fraction, ["cuda:0"])


def test_limits_only_cuda_devices(monkeypatch):
    calls = []
    monkeypatch.setattr(device_utils, "HAS_CUDA", True)
    monkeypatch.setattr(torch.cuda, "set_per_process_memory_fraction", lambda fraction, index: calls.append((fraction, index)))
    assert device_utils.set_vram_limit_fraction(0.95, ["cpu", "cuda:1", torch.device("cuda", 0)]) == ["cuda:1", "cuda:0"]
    assert calls == [(0.95, 1), (0.95, 0)]


def test_training_parser_has_the_option():
    import argparse

    from library import train_util

    parser = argparse.ArgumentParser()
    train_util.add_training_arguments(parser, True)
    assert parser.parse_args(["--vram_limit_fraction", "0.9"]).vram_limit_fraction == 0.9
