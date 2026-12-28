"""Model loading for Phase 1 capture."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.utils.hub import cached_file, extract_commit_hash


def load_gpt2(
    model_name: str = "openai-community/gpt2",
    device: str = "cpu",
) -> tuple[torch.nn.Module, Any]:
    """Load GPT-2 in eval mode on the requested device."""
    # Resolve once, then pin both loads. Some Transformers versions discard
    # the commit hash on the returned objects. A local directory is not a pin.
    revision = None
    if not Path(model_name).is_dir():
        revision = extract_commit_hash(cached_file(model_name, "config.json"), None)
    tokenizer = AutoTokenizer.from_pretrained(model_name, revision=revision)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(model_name, revision=revision)
    # These are private markers, not part of the transformers API.
    setattr(model, "_citizen42_revision", revision)  # noqa: B010
    setattr(tokenizer, "_citizen42_revision", revision)  # noqa: B010
    model.to(device)  # type: ignore[arg-type]  # transformers stub overload
    model.eval()
    return model, tokenizer
