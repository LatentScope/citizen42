#!/usr/bin/env python3
"""Independent check for activation_stats.json.

Recomputes a subset of the reported numbers through a different linear-algebra
path (eigenvalues of the layer covariance rather than SVD) and fails loudly on
any material discrepancy.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np


def effective_rank_eigh(x: np.ndarray) -> float:
    x = x.astype(np.float64, copy=False)
    cov = x.T @ x
    vals = np.linalg.eigvalsh(cov)
    vals = np.clip(vals, 0.0, None)
    s = np.sqrt(vals)
    s = s[np.isfinite(s) & (s > 0)]
    if s.size == 0:
        return 0.0
    return float((s.sum() ** 2) / (s**2).sum())


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        return float("nan")
    return float(np.dot(a, b) / (na * nb))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--stats", required=True, type=Path)
    args = parser.parse_args()

    with np.load(args.input) as data:
        hidden = data["hidden_states"]
    manifest = json.loads(args.input.with_suffix(".json").read_text(encoding="utf-8"))
    result = json.loads(args.stats.read_text(encoding="utf-8"))

    errors: list[str] = []
    if hidden.ndim != 3:
        errors.append(f"hidden shape is not 3D: {hidden.shape}")
    if hidden.shape != (
        int(manifest["metadata"]["num_layers"]),
        int(manifest["metadata"]["seq_len"]),
        int(manifest["metadata"]["hidden_size"]),
    ):
        errors.append("NPZ shape does not match manifest")
    if len(result.get("layers", [])) != hidden.shape[0]:
        errors.append("layer count in stats does not match NPZ")
    if "descriptive" not in result.get("status", "").lower():
        errors.append("stats status is not marked descriptive")

    max_diffs: dict[str, float] = {}
    for i, row in enumerate(result.get("layers", [])):
        if i >= hidden.shape[0]:
            break
        x = hidden[i]
        expected = {
            "mean": float(x.mean()),
            "std": float(x.std()),
            "min": float(x.min()),
            "max": float(x.max()),
            "mean_abs": float(np.abs(x).mean()),
            "finite_fraction": float(np.isfinite(x).mean()),
            "near_zero_fraction": float((np.abs(x) < 1e-12).mean()),
            "effective_rank": effective_rank_eigh(x),
        }
        for key, value in expected.items():
            reported = float(row[key])
            # SVD of a float32 matrix and the covariance eigenvalue path can
            # differ in the fourth significant figure. Use a tighter tolerance
            # for ordinary moments and a documented one for effective rank.
            tolerance = 1e-4 if key == "effective_rank" else 1e-6
            if not math.isclose(reported, value, rel_tol=tolerance, abs_tol=1e-9):
                errors.append(
                    f"layer {i} {key}: reported {reported}, recomputed {value}"
                )
            max_diffs[key] = max(max_diffs.get(key, 0.0), abs(reported - value))

    cosines = result.get("consecutive_mean_cosine", [])
    means = [hidden[i].mean(axis=0) for i in range(hidden.shape[0])]
    for i in range(1, len(means)):
        expected = cosine(means[i - 1], means[i])
        reported = cosines[i] if i < len(cosines) else None
        if reported is None or not math.isclose(
            float(reported), expected, rel_tol=1e-6, abs_tol=1e-9
        ):
            errors.append(
                f"consecutive cosine at {i}: reported {reported}, recomputed {expected}"
            )

    md = args.stats.with_suffix(".md")
    if not md.exists():
        errors.append(f"missing markdown: {md}")
    else:
        text = md.read_text(encoding="utf-8")
        if "descriptive" not in text.lower() or "Interpretation boundary" not in text:
            errors.append("markdown is missing the descriptive/interpretation boundary")

    if errors:
        print("FAIL")
        for error in errors:
            print(f"- {error}")
        return 1

    print("PASS: independent recomputation matches")
    print(f"max_abs_diff: {max(max_diffs.values(), default=0.0):.3e}")
    print(f"layers_checked: {len(result.get('layers', []))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
