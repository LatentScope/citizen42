"""Model loading for Phase 1 capture."""

from __future__ import annotations

from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def load_gpt2(
    model_name: str = "openai-community/gpt2",
    device: str = "cpu",
) -> tuple[torch.nn.Module, Any]:
    """Load GPT-2 in eval mode on the requested device."""
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model: torch.nn.Module = AutoModelForCausalLM.from_pretrained(model_name)
    model.to(device)
    model.eval()
    return model, tokenizer
