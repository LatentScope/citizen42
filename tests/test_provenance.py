"""Synthetic, offline checks for capture provenance."""

import json
from unittest.mock import patch

import pytest
from transformers import GPT2Config, GPT2LMHeadModel

from citizen42.capture import capture, load_capture, save_capture
from citizen42.model import load_gpt2
from scripts.verify_capture import verify_capture

MODEL_SHA = "0123456789abcdef" * 2 + "01234567"
TOKENIZER_SHA = "abcdef0123456789" * 2 + "abcdef01"


@pytest.fixture
def tiny(local_tokenizer, monkeypatch):
    model = GPT2LMHeadModel(
        GPT2Config(
            vocab_size=8,
            bos_token_id=0,
            eos_token_id=0,
            n_positions=32,
            n_embd=8,
            n_layer=1,
            n_head=1,
        )
    ).eval()
    model.name_or_path = "org/tiny"
    monkeypatch.setattr(local_tokenizer, "name_or_path", "org/words")
    return model, local_tokenizer


def test_provenance_roundtrip(tiny, tmp_path, monkeypatch):
    model, tokenizer = tiny
    model.config._commit_hash = MODEL_SHA
    monkeypatch.setitem(tokenizer.init_kwargs, "_commit_hash", TOKENIZER_SHA)
    result = capture("hello world", model, tokenizer, with_logits=True)
    path = tmp_path / "sample.npz"
    save_capture(result, path)
    meta = json.loads(path.with_suffix(".json").read_text())["metadata"]
    assert load_capture(path).metadata == meta == result.metadata
    assert meta["provenance_version"] == 1
    assert meta["model_name"] == "org/tiny"
    assert meta["model_revision"] == MODEL_SHA
    assert meta["tokenizer_name"] == "org/words"
    assert meta["tokenizer_revision"] == TOKENIZER_SHA
    assert meta["dtype"] == "torch.float32"
    assert meta["device"] == "cpu"
    assert meta["logits_source"] == "outputs.logits"
    assert meta["logits_position"] == 1


def test_unresolved_tokenizer_does_not_inherit_model_revision(tiny, monkeypatch):
    model, tokenizer = tiny
    model.config._commit_hash = MODEL_SHA
    monkeypatch.setitem(tokenizer.init_kwargs, "revision", "main")
    meta = capture("hello world", model, tokenizer).metadata
    assert meta["model_revision"] == MODEL_SHA
    assert meta["tokenizer_revision"] is None
    assert "logits_source" not in meta and "logits_position" not in meta


def test_missing_tokenizer_kwargs_leave_revision_unresolved(tiny, monkeypatch):
    model, tokenizer = tiny
    monkeypatch.setattr(tokenizer, "init_kwargs", None)
    meta = capture("hello world", model, tokenizer).metadata
    assert meta["tokenizer_revision"] is None


def test_loader_pins_both_loads_to_resolved_snapshot(tiny):
    model, tokenizer = tiny
    snapshot = f"/cache/snapshots/{MODEL_SHA}/config.json"
    with (
        patch("citizen42.model.cached_file", return_value=snapshot, create=True),
        patch(
            "citizen42.model.AutoModelForCausalLM.from_pretrained", return_value=model
        ) as lm,
        patch(
            "citizen42.model.AutoTokenizer.from_pretrained", return_value=tokenizer
        ) as tok,
    ):
        loaded = load_gpt2("org/tiny")
    lm.assert_called_once_with("org/tiny", revision=MODEL_SHA)
    tok.assert_called_once_with("org/tiny", revision=MODEL_SHA)
    meta = capture("hello world", *loaded).metadata
    assert meta["model_revision"] == meta["tokenizer_revision"] == MODEL_SHA


@pytest.mark.parametrize("local", [True, False], ids=["directory", "unresolved-hub"])
def test_unpinned_load_is_replay_only(tiny, tmp_path, local, monkeypatch):
    model, tokenizer = tiny
    name = str(tmp_path) if local else "org/tiny"
    with patch(
        "citizen42.model.cached_file", return_value="/cache/config.json"
    ) as lookup:
        if local:
            model.save_pretrained(tmp_path)
            tokenizer.save_pretrained(tmp_path)
            loaded = load_gpt2(name)
            lookup.assert_not_called()
        else:
            model.config._commit_hash = MODEL_SHA
            monkeypatch.setitem(tokenizer.init_kwargs, "_commit_hash", TOKENIZER_SHA)
            with (
                patch(
                    "citizen42.model.AutoModelForCausalLM.from_pretrained",
                    return_value=model,
                ),
                patch(
                    "citizen42.model.AutoTokenizer.from_pretrained",
                    return_value=tokenizer,
                ),
            ):
                loaded = load_gpt2(name)
            lookup.assert_called_once_with(name, "config.json")
    result = capture("hello world", *loaded, with_logits=True)
    assert result.metadata["model_revision"] is None
    assert result.metadata["tokenizer_revision"] is None
    path = tmp_path / "sample.npz"
    save_capture(result, path)
    verify_capture(path, record=True)
    verify_capture(path)
    assert load_capture(path).metadata == result.metadata
    with pytest.raises(ValueError, match="metadata.model_revision"):
        verify_capture(path, strict=True)


def test_cannot_label_partial_logits_as_final(tiny, monkeypatch):
    model, tokenizer = tiny
    forward = model.forward

    def partial(**kwargs):
        output = forward(**kwargs)
        output.logits = output.logits[:, :1, :]
        return output

    monkeypatch.setattr(model, "forward", partial)
    with pytest.raises(ValueError, match="logits"):
        capture("hello world", model, tokenizer, with_logits=True)
