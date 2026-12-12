#!/usr/bin/env python3
"""Inspect saved captures: layer/token statistics and provenance.

Reads ``*.npz`` + sibling ``*.json`` manifests written by ``save_capture`` (or
by the LS-011 export). Emits a JSON document and a compact human table.

Scope (LS-012): read-only inspection of captures already on disk. It computes
per-layer sequence statistics from the hidden states and reports provenance
from the manifest; it does not train, fit or modify anything.

Exits 0 with a document on stdout when every inspected capture is finite and
manifest-consistent; exits 1 when a capture fails validation, 2 on usage error.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

STATS_KEYS = ("mean_abs", "std", "finite", "norm_l2")


def inspect_capture(npz_path: Path) -> dict[str, Any]:
    manifest_path = npz_path.with_suffix(".json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    with np.load(npz_path) as data:
        hidden_states = data["hidden_states"]
        token_ids = data["token_ids"]

    if hidden_states.ndim != 3:
        raise ValueError(
            f"{npz_path.name}: hidden_states must be 3-D, got {hidden_states.shape}"
        )
    layers, seq_len, hidden_size = hidden_states.shape
    if token_ids.shape[0] != seq_len:
        raise ValueError(
            f"{npz_path.name}: token_ids length {token_ids.shape[0]} != seq_len {seq_len}"
        )
    if manifest["metadata"].get("num_layers") != layers:
        raise ValueError(f"{npz_path.name}: manifest num_layers != tensor layers")
    if manifest["metadata"].get("seq_len") != seq_len:
        raise ValueError(f"{npz_path.name}: manifest seq_len != tensor seq_len")
    if manifest["metadata"].get("hidden_size") != hidden_size:
        raise ValueError(f"{npz_path.name}: manifest hidden_size != tensor width")
    if manifest.get("token_ids") is not None:
        manifest_token_ids = manifest["token_ids"]
        if len(manifest_token_ids) != token_ids.shape[0]:
            raise ValueError(
                f"{npz_path.name}: manifest token_ids length {len(manifest_token_ids)} "
                f"!= tensor seq_len {token_ids.shape[0]}"
            )
        if [int(i) for i in manifest_token_ids] != [int(i) for i in token_ids.tolist()]:
            raise ValueError(f"{npz_path.name}: manifest token_ids != tensor token_ids")

    finite = bool(np.isfinite(hidden_states).all())
    per_layer = []
    for layer in range(layers):
        block = hidden_states[layer]
        per_layer.append(
            {
                "layer": layer,
                "shape": list(block.shape),
                "mean_abs": float(np.abs(block).mean()),
                "std": float(block.std()),
                "norm_l2": float(np.linalg.norm(block)),
            }
        )

    return {
        "capture": npz_path.name,
        "manifest": manifest_path.name,
        "model_name": manifest.get("model_name"),
        "text": manifest.get("text"),
        "tokens": manifest.get("tokens"),
        "token_ids": [int(i) for i in token_ids.tolist()],
        "shape": [int(layers), int(seq_len), int(hidden_size)],
        "metadata": manifest["metadata"],
        "finite": finite,
        "stats": {key: per_layer if key != "finite" else finite for key in STATS_KEYS},
        "per_layer": per_layer,
        "provenance": {
            "manifest_fields": sorted(manifest.keys()),
            "metadata_fields": sorted(manifest["metadata"].keys()),
            "npz_arrays": ["hidden_states", "token_ids"],
            "source": manifest.get("model_name"),
        },
        "errors": [] if finite else ["non-finite values in hidden states"],
    }


def summarize(documents: list[dict[str, Any]]) -> dict[str, Any]:
    failed = [doc["capture"] for doc in documents if doc["errors"]]
    shapes = {tuple(doc["shape"]) for doc in documents if doc["shape"] is not None}
    return {
        "captures_inspected": len(documents),
        "captures_ok": len(documents) - len(failed),
        "failed": failed,
        "shapes": [list(shape) for shape in sorted(shapes)],
        "models": sorted(
            {str(doc["model_name"]) for doc in documents if doc["model_name"]}
        ),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="inspect_captures.py",
        description="Read-only layer/token inspection of saved captures.",
    )
    parser.add_argument(
        "paths",
        nargs="*",
        type=Path,
        help="capture .npz paths or directories (default: artifacts/captures)",
    )
    parser.add_argument("--json", action="store_true", help="emit JSON only")
    args = parser.parse_args(argv)

    roots = args.paths or [Path("artifacts/captures")]
    npz_paths: list[Path] = []
    for root in roots:
        if root.is_dir():
            npz_paths.extend(sorted(root.glob("*.npz")))
        else:
            npz_paths.append(root)
    npz_paths = [path for path in npz_paths if path.is_file()]

    if not npz_paths:
        if args.json:
            print(
                json.dumps(
                    {
                        "captures": [],
                        "summary": {
                            "captures_inspected": 0,
                            "captures_ok": 0,
                            "failed": [],
                            "shapes": [],
                            "models": [],
                        },
                    }
                )
            )
        else:
            print("no captures found", file=sys.stderr)
        return 2

    # Directories are expanded here so every element handed to inspect_capture
    # is a concrete file; a nonexistent path becomes a failed capture.
    resolved: list[Path] = []
    unknown: list[Path] = []
    for path in npz_paths:
        if path.is_dir():
            found = sorted(path.glob("*.npz"))
            if not found:
                unknown.append(path)
            resolved.extend(found)
        elif path.is_file():
            resolved.append(path)
        else:
            unknown.append(path)

    documents: list[dict[str, Any]] = []
    for path in unknown:
        documents.append(
            {
                "capture": path.name,
                "manifest": None,
                "model_name": None,
                "text": None,
                "tokens": None,
                "token_ids": [],
                "shape": None,
                "metadata": {},
                "finite": False,
                "stats": {},
                "per_layer": [],
                "provenance": {},
                "errors": [f"no captures or file found: {path}"],
            }
        )

    for path in resolved:
        try:
            documents.append(inspect_capture(path))
        except Exception as exc:  # noqa: BLE001 - report per-capture failure
            documents.append(
                {
                    "capture": path.name,
                    "manifest": None,
                    "model_name": None,
                    "text": None,
                    "tokens": None,
                    "token_ids": [],
                    "shape": None,
                    "metadata": {},
                    "finite": False,
                    "stats": {},
                    "per_layer": [],
                    "provenance": {},
                    "errors": [str(exc)],
                }
            )

    summary = summarize(documents)
    document = {"captures": documents, "summary": summary}

    if not args.json:
        for doc in documents:
            print(f"{doc['capture']}: shape={doc['shape']} finite={doc['finite']}")
            for layer in doc["per_layer"][:4]:
                print(
                    f"  layer {layer['layer']:2d} mean_abs={layer['mean_abs']:.4f} "
                    f"std={layer['std']:.4f} l2={layer['norm_l2']:.1f}"
                )
            if len(doc["per_layer"]) > 4:
                print(f"  ... {len(doc['per_layer']) - 4} more layers")
            for error in doc["errors"]:
                print(f"  ERROR: {error}")
        print(json.dumps(summary, indent=2))
    else:
        print(json.dumps(document, indent=2))

    return 0 if not summary["failed"] else 1


if __name__ == "__main__":
    sys.exit(main())
