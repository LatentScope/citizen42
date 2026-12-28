import numpy as np
import pytest

from citizen42.capture import capture, save_capture
from citizen42.model import load_gpt2
from scripts.verify_capture import verify_capture

pytestmark = pytest.mark.integration


def test_gpt2_small_capture(tmp_path):
    model, tokenizer = load_gpt2()
    result = capture("The capital of France is", model, tokenizer, with_logits=True)

    assert result.hidden_states.shape == (13, len(result.token_ids), 768)
    assert np.isfinite(result.hidden_states).all()
    assert len(result.tokens) == len(result.token_ids)
    assert result.metadata["model_name"].endswith("gpt2")
    assert result.metadata["model_revision"] == result.metadata["tokenizer_revision"]
    path = tmp_path / "gpt2.npz"
    save_capture(result, path)
    verify_capture(path, record=True)
    verify_capture(path, strict=True)
