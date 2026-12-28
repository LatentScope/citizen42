"""Check a capture pair against an explicitly recorded SHA-256 baseline."""

import argparse
import hashlib
import io
import json
import math
import re
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np


def require(ok: bool, field: str) -> None:
    if not ok:
        raise ValueError(f"invalid {field}")


def unique(items: list) -> dict:
    result = dict(items)
    require(len(result) == len(items), "duplicate JSON key")
    return result


def finite(value: str) -> float:
    number = float(value)
    require(math.isfinite(number), "JSON number")
    return number


def integers(values: list, expected: list) -> bool:
    return (
        isinstance(values, list)
        and all(type(v) is int for v in values)
        and values == expected
    )


def validate_provenance(m: dict) -> None:
    """Require the v1 single-input provenance needed for final-logit scoring."""
    meta = m["metadata"]
    version = meta.get("provenance_version")
    require(type(version) is int and version == 1, "metadata.provenance_version")
    for key in ("model_name", "tokenizer_name"):
        name = meta.get(key)
        require(
            isinstance(name, str)
            and name.strip().lower()
            not in ("", "model", "tokenizer", "unknown", "none", "unresolved"),
            f"metadata.{key}",
        )
    for key in ("model_revision", "tokenizer_revision"):
        revision = meta.get(key)
        require(
            isinstance(revision, str)
            and re.fullmatch(r"[0-9a-f]{40}", revision) is not None
            and revision != "0" * 40,
            f"metadata.{key}",
        )
    require(
        meta.get("dtype")
        in ("torch.float16", "torch.bfloat16", "torch.float32", "torch.float64"),
        "metadata.dtype",
    )
    device = meta.get("device")
    require(
        isinstance(device, str)
        and re.fullmatch(r"(?:cpu|cuda|mps|xpu)(?::(?:0|[1-9][0-9]*))?", device)
        is not None,
        "metadata.device",
    )
    require("prompts" in m, "prompts")
    require(meta.get("logits") is True, "metadata.logits")
    require(meta.get("logits_source") == "outputs.logits", "metadata.logits_source")
    position = meta.get("logits_position")
    require(
        type(position) is int and position == meta["seq_len"] - 1,
        "metadata.logits_position",
    )


def validate(archive: bytes, raw: bytes, *, strict: bool = False) -> None:
    """Check the bytes, not the baseline. Use verify_capture for scoring."""
    m = json.loads(
        raw.decode(),
        object_pairs_hook=unique,
        parse_float=finite,
        parse_constant=finite,
    )
    meta = m["metadata"]
    require(isinstance(meta, dict), "metadata")
    for key in ("model_name", "text"):
        require(isinstance(m[key], str) and bool(m[key].strip()), key)
    require(
        meta.get("model_name", m["model_name"]) == m["model_name"],
        "metadata.model_name",
    )
    with ZipFile(io.BytesIO(archive)) as z:
        keys = sorted(z.namelist())
        has_logits = "logits.npy" in keys
        expected = ["hidden_states.npy", "token_ids.npy"]
        if has_logits:
            expected.append("logits.npy")
        require(keys == sorted(expected), "NPZ members")
    with np.load(io.BytesIO(archive), allow_pickle=False) as data:
        h = data["hidden_states"]
        require(
            h.ndim == 3
            and min(h.shape) > 0
            and h.dtype == np.float32
            and np.isfinite(h).all(),
            "hidden_states",
        )
        for field, size in zip(
            ("num_layers", "seq_len", "hidden_size"), h.shape, strict=True
        ):
            require(type(meta[field]) is int and meta[field] == size, field)
        ids = data["token_ids"]
        require(
            ids.shape == (h.shape[1],)
            and ids.dtype.kind in "iu"
            and (ids >= 0).all()
            and integers(m["token_ids"], ids.tolist()),
            "token_ids",
        )
        tokens = m["tokens"]
        require(
            isinstance(tokens, list)
            and len(tokens) == ids.size
            and all(isinstance(t, str) for t in tokens),
            "tokens",
        )
        if "prompts" in m:
            prompts = m["prompts"]
            require(
                isinstance(prompts, list)
                and len(prompts) == 1
                and prompts[0]["text"] == m["text"]
                and integers(prompts[0]["token_ids"], ids.tolist()),
                "prompts",
            )
        require(meta.get("logits", False) is has_logits, "metadata.logits")
        if strict:
            validate_provenance(m)
        if has_logits:
            scores = data["logits"]
            require(
                scores.ndim == 1
                and scores.size > 0
                and scores.dtype == np.float32
                and np.isfinite(scores).all(),
                "logits",
            )
            if strict:
                require(
                    (ids < scores.size).all(), "token_ids outside logits vocabulary"
                )
            require(integers(m["logits_shape"], list(scores.shape)), "logits_shape")
            require(
                m["logits_sha256"] == hashlib.sha256(scores.tobytes()).hexdigest(),
                "logits_sha256",
            )
            require(
                integers(m["next_token_ids"], [int(scores.argmax())]), "next_token_ids"
            )
        else:
            require(
                m.get("next_token_ids") is None
                and not {"logits_shape", "logits_sha256"}.intersection(m),
                "unexpected logits metadata",
            )


def verify_capture(
    path: str | Path, *, strict: bool = False, record: bool = False
) -> Path:
    """Verify against a trusted baseline, or exclusively create one with record=True."""
    p = Path(path)
    if p.suffix != ".npz":
        raise ValueError("expected .npz")
    manifest = p.with_suffix(".json")
    side = p.with_suffix(".sha256")
    archive = p.read_bytes()
    raw = manifest.read_bytes()
    require(not any(c in p.name for c in "\r\n\\"), "filename")
    validate(archive, raw, strict=strict)
    expected = "".join(
        f"{hashlib.sha256(data).hexdigest()}  {path.name}\n"
        for data, path in [(archive, p), (raw, manifest)]
    ).encode()
    if record:
        with side.open("xb") as out:
            out.write(expected)
    elif side.read_bytes() != expected:
        raise ValueError("SHA-256 mismatch or invalid baseline")
    return side


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("capture", type=Path)
    parser.add_argument(
        "--record",
        action="store_true",
        help="create a new baseline without overwriting",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="require resolved provenance and final logits for scoring",
    )
    args = parser.parse_args()
    try:
        side = verify_capture(args.capture, strict=args.strict, record=args.record)
    except Exception as exc:  # noqa: BLE001 - CLI boundary for archive and decoder errors
        print(f"Capture check failed: {exc}", file=sys.stderr)
        return 1
    print("Recorded" if args.record else "Verified", side)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
