"""Tests for LS-014: optional logits/next-token ids and paired prompts.

The tiny model is a GPT2LMHeadModel, so the LM head exists; logits are asserted
against a separate recompute of the final position so the test checks the model
path, not just that an array is present.
"""
import json

import numpy as np
import pytest
import torch
from transformers import GPT2Config, GPT2LMHeadModel, GPT2TokenizerFast

from latentscope.capture import capture, load_capture, save_capture


@pytest.fixture(scope="module")
def tiny_model_and_tokenizer():
    config = GPT2Config(
        vocab_size=50257,
        n_positions=32,
        n_embd=32,
        n_layer=2,
        n_head=4,
        n_inner=64,
    )
    model = GPT2LMHeadModel(config).eval()
    tokenizer = GPT2TokenizerFast.from_pretrained("openai-community/gpt2")
    return model, tokenizer


def test_capture_without_logits_has_no_logits(tiny_model_and_tokenizer):
    model, tokenizer = tiny_model_and_tokenizer
    result = capture("hello world", model, tokenizer)
    assert result.logits is None
    assert result.next_token_ids is None
    assert result.metadata["logits"] is False


def test_capture_with_logits_matches_recompute(tiny_model_and_tokenizer):
    model, tokenizer = tiny_model_and_tokenizer
    result = capture("independent verifier check", model, tokenizer, with_logits=True)

    assert result.logits is not None
    assert result.logits.shape == (model.config.vocab_size,)
    encoded = tokenizer("independent verifier check", return_tensors="pt")
    with torch.no_grad():
        expected = model(input_ids=encoded["input_ids"]).logits[0, -1].float().numpy()
    np.testing.assert_allclose(result.logits, expected, rtol=1e-5, atol=1e-6)
    assert result.next_token_ids == [int(np.argmax(expected))]
    assert result.metadata["logits"] is True


def test_save_load_roundtrip_with_logits(tiny_model_and_tokenizer, tmp_path):
    model, tokenizer = tiny_model_and_tokenizer
    result = capture("roundtrip", model, tokenizer, with_logits=True)
    out = tmp_path / "cap.npz"
    save_capture(result, out)

    loaded = load_capture(out)
    assert loaded.logits is not None
    np.testing.assert_allclose(loaded.logits, result.logits, rtol=1e-6, atol=1e-6)
    assert loaded.next_token_ids == result.next_token_ids
    assert loaded.token_ids == result.token_ids
    manifest = json.loads(out.with_suffix(".json").read_text())
    assert manifest["logits_sha256"] is not None
    assert manifest["prompts"] == [{"text": "roundtrip", "token_ids": result.token_ids}]


def test_capture_rejects_empty_text_with_logits(tiny_model_and_tokenizer):
    model, tokenizer = tiny_model_and_tokenizer
    with pytest.raises(ValueError, match="non-empty"):
        capture("   ", model, tokenizer, with_logits=True)


def test_prompts_default_to_single_entry(tiny_model_and_tokenizer, tmp_path):
    model, tokenizer = tiny_model_and_tokenizer
    result = capture("single", model, tokenizer)
    out = tmp_path / "single.npz"
    save_capture(result, out)
    loaded = load_capture(out)
    assert loaded.prompts == [{"text": "single", "token_ids": result.token_ids}]
    assert loaded.logits is None
