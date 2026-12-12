"""Replay, compare and export activations for LS-011."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _load(path: Path) -> tuple[np.ndarray, dict]:
    with np.load(path) as data:
        hidden = data["hidden_states"]
    manifest = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    return hidden, manifest


def _check_manifest(manifest: dict, hidden: np.ndarray) -> list[str]:
    errors = []
    meta = manifest.get("metadata", {})
    expected = (meta.get("num_layers"), meta.get("seq_len"), meta.get("hidden_size"))
    if hidden.shape != tuple(int(v) for v in expected):
        errors.append(f"shape {hidden.shape} does not match metadata {expected}")
    if not np.isfinite(hidden).all():
        errors.append("hidden states contain non-finite values")
    return errors


def _token_ids(path: Path, manifest: dict) -> np.ndarray:
    """Load token ids from the NPZ, falling back to the manifest.

    When the NPZ carries no token_ids key, the manifest ids are used and a
    warning is emitted so a caller can tell which source was read.
    """
    with np.load(path) as data:
        if "token_ids" in data.files:
            return data["token_ids"]
    print(f"warning: {path} has no token_ids key; using the manifest", file=sys.stderr)
    return np.asarray(manifest.get("token_ids", []))


def compare(a: Path, b: Path) -> dict:
    ha, ma = _load(a)
    hb, mb = _load(b)
    errors: list[str] = []
    if ha.shape != hb.shape:
        errors.append(f"shape mismatch: {ha.shape} vs {hb.shape}")
        return {"a": str(a), "b": str(b), "errors": errors, "identical": False}
    errors.extend(_check_manifest(ma, ha))
    errors.extend(_check_manifest(mb, hb))
    ids_a = _token_ids(a, ma)
    ids_b = _token_ids(b, mb)
    if ids_a.shape != ids_b.shape:
        errors.append(f"token id shape mismatch: {ids_a.shape} vs {ids_b.shape}")
    max_abs = float(np.max(np.abs(ha - hb))) if ha.size else 0.0
    return {
        "a": str(a),
        "b": str(b),
        "shape": list(ha.shape),
        "identical_tensors": max_abs == 0.0 and not errors,
        "max_abs_diff": max_abs,
        "same_token_ids": ids_a.tolist() == ids_b.tolist(),
        "same_text": ma.get("text") == mb.get("text"),
        "errors": errors,
    }


def export(a: Path, out: Path) -> dict:
    hidden, manifest = _load(a)
    errors = _check_manifest(manifest, hidden)
    if errors:
        return {
            "exported_to": None,
            "shape": list(hidden.shape),
            "files": [],
            "errors": errors,
        }
    out.mkdir(parents=True, exist_ok=True)
    ids = _token_ids(a, manifest)
    np.savez_compressed(out / f"{a.stem}.npz", hidden_states=hidden, token_ids=ids)
    export_manifest = dict(manifest)
    export_manifest["sha256"] = hashlib.sha256(a.read_bytes()).hexdigest()
    export_manifest["replayed_shape"] = list(hidden.shape)
    (out / f"{a.stem}.json").write_text(
        json.dumps(export_manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return {
        "exported_to": str(out),
        "shape": list(hidden.shape),
        "files": [f"{a.stem}.npz", f"{a.stem}.json"],
        "errors": [],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    replay = sub.add_parser(
        "replay", help="reload a capture and print its integrity check"
    )
    replay.add_argument("--input", required=True, type=Path)
    replay.add_argument("--output", type=Path)

    compare_cmd = sub.add_parser("compare", help="compare two captures")
    compare_cmd.add_argument("a", type=Path)
    compare_cmd.add_argument("b", type=Path)
    compare_cmd.add_argument("--output", type=Path)

    export_cmd = sub.add_parser("export", help="export a capture into a directory")
    export_cmd.add_argument("--input", required=True, type=Path)
    export_cmd.add_argument("--output-dir", required=True, type=Path)

    args = parser.parse_args()
    if args.command == "replay":
        hidden, manifest = _load(args.input)
        errors = _check_manifest(manifest, hidden)
        ids = _token_ids(args.input, manifest)
        if ids.tolist() != manifest.get("token_ids"):
            errors.append("NPZ token ids do not match the manifest token_ids")
        result = {
            "input": str(args.input),
            "sha256": manifest.get("sha256"),
            "shape": list(hidden.shape),
            "dtype": str(hidden.dtype),
            "finite": bool(np.isfinite(hidden).all()),
            "token_ids": ids.tolist(),
            "token_ids_in_manifest": manifest.get("token_ids"),
            "metadata_layers": manifest["metadata"]["num_layers"],
            "metadata_hidden_size": manifest["metadata"]["hidden_size"],
            "errors": errors,
        }
        if args.output:
            args.output.write_text(
                json.dumps(result, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            print(f"Wrote {args.output}")
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 1 if errors else 0

    if args.command == "compare":
        result = compare(args.a, args.b)
        if args.output:
            args.output.write_text(
                json.dumps(result, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            print(f"Wrote {args.output}")
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0 if not result["errors"] else 1

    if args.command == "export":
        result = export(args.input, args.output_dir)
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0 if not result["errors"] else 1

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
