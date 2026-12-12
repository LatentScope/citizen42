import numpy as np
import pytest

from latentscope.capture import capture
from latentscope.model import load_gpt2

pytestmark = pytest.mark.integration


def test_gpt2_small_capture():
    model, tokenizer = load_gpt2()
    result = capture("The capital of France is", model, tokenizer)

    assert result.hidden_states.shape == (13, len(result.token_ids), 768)
    assert np.isfinite(result.hidden_states).all()
    assert len(result.tokens) == len(result.token_ids)
    assert result.metadata["model_name"].endswith("gpt2")
