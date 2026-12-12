#!/usr/bin/env python3
"""Descriptive activation statistics for a LatentScope capture.

This script measures aggregate properties of saved hidden states. It does not
interpret, attribute or causally explain behaviour. Effective rank is a
participation ratio and is limited by sequence length.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np


def _finite_fraction(x: np.ndarray) -> float:
    return float(np.isfinite(x).mean())


def _effective_rank(x: np.ndarray) -> float:
    """Participation ratio from singular values: (sum s)^2 / sum(s^2)."""
    # Cast to float64 for the decomposition; the stored data is float32 but
    # the covariance/SVD paths are sensitive to accumulated precision.
    x = x.astype(np.float64, copy=False)
    s = np.linalg.svd(x, compute_uv=False)
    s = s[np.isfinite(s) & (s > 0)]
    if s.size == 0:
        return 0.0
    return float((s.sum() ** 2) / (s**2).sum())


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        return float("nan")
    return float(np.dot(a, b) / (na * nb))


def analyse(path: Path) -> dict[str, Any]:
    with np.load(path) as data:
        hidden = data["hidden_states"]
    manifest_path = path.with_suffix(".json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    if hidden.ndim != 3:
        raise ValueError(f"expected (layers, seq, hidden), got {hidden.shape}")
    layers, seq, hidden_size = hidden.shape
    if hidden.shape != (
        int(manifest["metadata"]["num_layers"]),
        int(manifest["metadata"]["seq_len"]),
        int(manifest["metadata"]["hidden_size"]),
    ):
        raise ValueError("NPZ shape does not match manifest metadata")
    if not np.isfinite(hidden).all():
        raise ValueError("hidden states contain non-finite values")

    layer_rows: list[dict[str, Any]] = []
    consecutive_cosines: list[float | None] = [None]
    previous_mean: np.ndarray | None = None
    for layer in range(layers):
        x = hidden[layer]
        row = {
            "layer": layer,
            "is_embedding": layer == 0,
            "mean": float(x.mean()),
            "std": float(x.std()),
            "min": float(x.min()),
            "max": float(x.max()),
            "mean_abs": float(np.abs(x).mean()),
            "finite_fraction": _finite_fraction(x),
            "effective_rank": _effective_rank(x),
            "near_zero_fraction": float((np.abs(x) < 1e-12).mean()),
        }
        layer_rows.append(row)
        mean_activation = x.mean(axis=0)
        if previous_mean is not None:
            consecutive_cosines.append(_cosine(previous_mean, mean_activation))
        previous_mean = mean_activation

    return {
        "label": "descriptive activation statistics",
        "status": "measured; descriptive only, not causal",
        "input": {
            "path": str(path),
            "sha256": _sha256(path),
            "manifest": str(manifest_path),
        },
        "manifest_summary": {
            "model_name": manifest.get("model_name"),
            "text": manifest.get("text"),
            "num_layers": layers,
            "seq_len": seq,
            "hidden_size": hidden_size,
        },
        "method": {
            "per_layer": "mean, std, min, max, mean absolute value, finite fraction, near-zero fraction",
            "effective_rank": "participation ratio of singular values of the layer matrix (seq x hidden); upper-bounded by sequence length",
            "consecutive_cosine": "cosine between layer-mean activation vectors",
        },
        "caveats": [
            "One prompt and five tokens; results are not a population estimate.",
            "Layer 0 is the embedding; later layers are post-block residual states.",
            "Effective rank is bounded by the five-token sequence length.",
            "These are descriptive statistics, not evidence of causation or mechanism.",
        ],
        "layers": layer_rows,
        "consecutive_mean_cosine": consecutive_cosines,
    }


def _sha256(path: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_markdown(result: dict[str, Any], path: Path) -> None:
    summary = result["manifest_summary"]
    lines = [
        "# Activation statistics — descriptive only",
        "",
        f"- Model: `{summary['model_name']}`",
        f"- Text: {summary['text']!r}",
        f"- Shape: `{summary['num_layers']} x {summary['seq_len']} x {summary['hidden_size']}`",
        f"- Status: {result['status']}",
        "",
        "## Caveats",
        "",
    ]
    lines.extend(f"- {item}" for item in result["caveats"])
    lines.extend(
        [
            "",
            "## Per-layer measurements",
            "",
            "| Layer | Mean | Std | Mean abs | Effective rank | Consecutive mean cosine |",
            "|---:|---:|---:|---:|---:|---:|",
        ]
    )
    cos_values = result["consecutive_mean_cosine"]
    for i, row in enumerate(result["layers"]):
        cos = "—" if i == 0 or cos_values[i] is None else f"{cos_values[i]:.4f}"
        lines.append(
            f"| {row['layer']} | {row['mean']:.6f} | {row['std']:.6f} | "
            f"{row['mean_abs']:.6f} | {row['effective_rank']:.2f} | {cos} |"
        )
    lines.extend(
        [
            "",
            "## Interpretation boundary",
            "",
            "These numbers describe the saved activation tensor for one prompt. They do not show that a layer, feature or direction causes behaviour, and they are not evidence of consciousness or human-like thought.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="capture .npz")
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()

    result = analyse(args.input)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.output_dir / "activation_stats.json"
    md_path = args.output_dir / "activation_stats.md"
    json_path.write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    write_markdown(result, md_path)
    print(f"Wrote {json_path} and {md_path}")
    print(
        f"shape={result['manifest_summary']['num_layers']}x"
        f"{result['manifest_summary']['seq_len']}x"
        f"{result['manifest_summary']['hidden_size']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
