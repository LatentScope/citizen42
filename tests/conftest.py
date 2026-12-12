"""Synthetic captures for file-format tests."""
import numpy as np
import pytest

from latentscope.capture import Capture, save_capture


@pytest.fixture
def sample_dir(tmp_path):
    folder = tmp_path / "artifacts" / "captures"
    for i, size in enumerate((10, 4)):
        tokens = [str(n) for n in range(size)]
        states = np.ones((13, size, 768), dtype=np.float32)
        metadata = dict(model_name="synthetic", seq_len=size, num_layers=13, hidden_size=768)
        sample = Capture("synthetic", " ".join(tokens), tokens, list(range(size)), states, metadata)
        save_capture(sample, folder / f"capture-{i:06d}.npz")
    return folder
