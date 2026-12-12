import json

import numpy as np
import pytest
import torch
from transformers import GPT2Config, GPT2LMHeadModel

from latentscope.capture import capture, load_capture, save_capture


@pytest.fixture(scope="module")
def tiny_model_and_tokenizer(local_tokenizer):
    config = GPT2Config(
        vocab_size=50257,
        n_positions=32,
        n_embd=32,
        n_layer=2,
        n_head=4,
        n_inner=64,
    )
    model = GPT2LMHeadModel(config).eval()
    return model, local_tokenizer


def test_capture_shape_and_tokens(tiny_model_and_tokenizer):
    model, tokenizer = tiny_model_and_tokenizer
    result = capture("hello world", model, tokenizer)

    assert result.hidden_states.shape == (
        model.config.n_layer + 1,
        len(result.token_ids),
        model.config.n_embd,
    )
    assert result.token_ids == tokenizer("hello world").input_ids
    assert result.tokens == tokenizer.convert_ids_to_tokens(result.token_ids)


def test_capture_hidden_states_are_finite(tiny_model_and_tokenizer):
    model, tokenizer = tiny_model_and_tokenizer
    result = capture("hello world", model, tokenizer)

    assert np.isfinite(result.hidden_states).all()


def test_capture_rejects_empty_text(tiny_model_and_tokenizer):
    model, tokenizer = tiny_model_and_tokenizer

    with pytest.raises(ValueError, match="text"):
        capture("", model, tokenizer)


def test_save_load_roundtrip(tiny_model_and_tokenizer, tmp_path):
    model, tokenizer = tiny_model_and_tokenizer
    result = capture("hello world", model, tokenizer)
    path = tmp_path / "capture.npz"

    save_capture(result, path)
    loaded = load_capture(path)

    np.testing.assert_allclose(loaded.hidden_states, result.hidden_states)
    assert loaded.token_ids == result.token_ids
    assert loaded.tokens == result.tokens
    assert (
        json.loads(path.with_suffix(".json").read_text())["model_name"]
        == result.model_name
    )


def test_empty_token_sequence_rejected_before_forward():
    with pytest.raises(ValueError, match="no tokens"):
        capture("input", None, lambda *args, **kwargs: {"input_ids": torch.empty(1, 0)})


def test_missing_logits_are_not_silently_ignored(tiny_model_and_tokenizer):
    model, tokenizer = tiny_model_and_tokenizer
    with pytest.raises(ValueError, match="no logits"):
        capture("hello world", model.transformer, tokenizer, with_logits=True)
