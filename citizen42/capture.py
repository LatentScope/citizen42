"""Activation capture for small transformer models.

LS-014 adds optional logits/next-token ids and a manifest-level ``prompts``
list for provenance. The hidden-state tensor itself is unchanged: it holds one
prompt, and ``with_logits`` adds final-position logits without recomputing the
residual stream. A true paired-capture API (two prompts and two tensors) is a
separate task; do not describe a single capture as a pair.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypedDict

import numpy as np
import torch


@dataclass(frozen=True)
class Capture:
    model_name: str
    text: str
    tokens: list[str]
    token_ids: list[int]
    hidden_states: np.ndarray
    metadata: dict[str, Any]
    logits: np.ndarray | None = None
    next_token_ids: list[int] | None = None
    prompts: list[dict[str, Any]] | None = None


def capture(
    text: str,
    model: torch.nn.Module,
    tokenizer: Any,
    *,
    with_logits: bool = False,
) -> Capture:
    """Capture residual-stream hidden states for one text input.

    Returns a tensor shaped ``(num_layers, seq_len, hidden_size)`` where layer 0
    is the embedding and later entries are post-block residual states. When
    ``with_logits`` is true the result also carries final-position logits and
    the argmax next-token id.
    """
    if not isinstance(text, str) or not text.strip():
        raise ValueError("text must be a non-empty string")

    encoded = tokenizer(text, return_tensors="pt", truncation=True)
    input_ids = encoded["input_ids"]
    if input_ids.numel() == 0:
        raise ValueError("text produced no tokens")

    with torch.no_grad():
        outputs = model(input_ids=input_ids, output_hidden_states=True)

    hidden_states = (
        torch.stack(outputs.hidden_states, dim=0).squeeze(1).float().cpu().numpy()
    )

    ids = input_ids[0].tolist()
    tokens = tokenizer.convert_ids_to_tokens(ids)

    logits_arr: np.ndarray | None = None
    next_ids: list[int] | None = None
    if with_logits:
        if getattr(outputs, "logits", None) is None:
            raise ValueError("model returned no logits; it may not have an LM head")
        if outputs.logits.ndim != 3 or outputs.logits.shape[:2] != input_ids.shape:
            raise ValueError("logits must cover every input position")
        logits_arr = outputs.logits[0, -1].float().cpu().numpy()
        next_ids = [int(np.argmax(logits_arr))]

    model_name = (
        getattr(model, "name_or_path", None)
        or getattr(model.config, "_name_or_path", None)
        or "model"
    )
    parameter = next(model.parameters())
    metadata = {
        "provenance_version": 1,
        "model_name": model_name,
        "model_revision": getattr(
            model, "_citizen42_revision", getattr(model.config, "_commit_hash", None)
        ),
        "tokenizer_name": getattr(tokenizer, "name_or_path", None),
        "tokenizer_revision": getattr(
            tokenizer,
            "_citizen42_revision",
            getattr(tokenizer, "_commit_hash", None)
            or (getattr(tokenizer, "init_kwargs", None) or {}).get("_commit_hash"),
        ),
        "num_layers": int(hidden_states.shape[0]),
        "seq_len": int(hidden_states.shape[1]),
        "hidden_size": int(hidden_states.shape[2]),
        "dtype": str(parameter.dtype),
        "device": str(parameter.device),
        "logits": with_logits,
    }
    if with_logits:
        metadata["logits_source"] = "outputs.logits"
        metadata["logits_position"] = len(ids) - 1

    return Capture(
        model_name=str(model_name),
        text=text,
        tokens=tokens,
        token_ids=[int(i) for i in ids],
        hidden_states=hidden_states,
        metadata=metadata,
        logits=logits_arr,
        next_token_ids=next_ids,
    )


class _CaptureArrays(TypedDict, total=False):
    hidden_states: np.ndarray
    token_ids: np.ndarray
    logits: np.ndarray


def save_capture(result: Capture, path: str | Path) -> None:
    """Save hidden states, optional logits and a JSON manifest next to ``path``."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays: _CaptureArrays = {
        "hidden_states": result.hidden_states,
        "token_ids": np.asarray(result.token_ids),
    }
    if result.logits is not None:
        arrays["logits"] = result.logits
    np.savez_compressed(path, **arrays)

    manifest: dict[str, Any] = {
        "model_name": result.model_name,
        "text": result.text,
        "tokens": result.tokens,
        "token_ids": result.token_ids,
        "metadata": result.metadata,
        "next_token_ids": result.next_token_ids,
        "prompts": result.prompts
        or [{"text": result.text, "token_ids": result.token_ids}],
    }
    if result.logits is not None:
        import hashlib

        manifest["logits_sha256"] = hashlib.sha256(
            np.ascontiguousarray(result.logits).tobytes()
        ).hexdigest()
        manifest["logits_shape"] = list(result.logits.shape)
    path.with_suffix(".json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def load_capture(path: str | Path) -> Capture:
    """Load a capture written by :func:`save_capture`."""
    path = Path(path)
    with np.load(path) as data:
        hidden_states = data["hidden_states"]
        token_ids = data["token_ids"].tolist()
        logits = data["logits"] if "logits" in data.files else None

    manifest = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    prompts = manifest.get("prompts")
    if prompts is None:
        prompts = [{"text": manifest["text"], "token_ids": manifest["token_ids"]}]
    return Capture(
        model_name=manifest["model_name"],
        text=manifest["text"],
        tokens=manifest["tokens"],
        token_ids=[int(i) for i in token_ids],
        hidden_states=hidden_states,
        metadata=manifest["metadata"],
        logits=logits,
        next_token_ids=manifest.get("next_token_ids"),
        prompts=prompts,
    )
