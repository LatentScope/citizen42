"""Tests for scripts/replay_captures.py (LS-011)."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "replay_captures.py"

CAPTURES = Path("artifacts/captures")
TMP = Path("artifacts")


@pytest.fixture(autouse=True)
def examples(sample_dir, monkeypatch):
    monkeypatch.chdir(sample_dir.parent.parent)


def run(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        check=False,
        capture_output=True,
        text=True,
    )


def test_replay_capture_has_no_errors() -> None:
    result = run("replay", "--input", str(CAPTURES / "capture-000000.npz"))
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["shape"] == [13, 10, 768]
    assert payload["errors"] == []
    assert payload["finite"] is True


def test_replay_rejects_token_id_mismatch(tmp_path: Path) -> None:
    src = CAPTURES / "capture-000001.npz"
    dst = tmp_path / "capture-bad.npz"
    shutil.copy(src, dst)
    manifest = json.loads(src.with_suffix(".json").read_text(encoding="utf-8"))
    manifest["token_ids"] = manifest["token_ids"][:-1] + [9999]
    dst.with_suffix(".json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    result = run("replay", "--input", str(dst))
    assert result.returncode != 0
    assert "token ids" in result.stdout


def test_compare_shape_mismatch_fails() -> None:
    result = run(
        "compare",
        str(CAPTURES / "capture-000000.npz"),
        str(CAPTURES / "capture-000001.npz"),
    )
    assert result.returncode != 0
    assert "shape mismatch" in result.stdout


def test_compare_identical_captures_pass() -> None:
    src = CAPTURES / "capture-000001.npz"
    same = TMP / "same.npz"
    shutil.copy(src, same)
    shutil.copy(src.with_suffix(".json"), same.with_suffix(".json"))
    result = run("compare", str(same), str(same))
    assert result.returncode == 0, result.stdout + result.stderr
    payload = json.loads(result.stdout)
    assert payload["identical_tensors"] is True
    assert payload["max_abs_diff"] == 0.0


def test_replay_manifest_fallback_when_npz_has_no_token_ids(tmp_path: Path) -> None:
    src = CAPTURES / "capture-000001.npz"
    dst = tmp_path / "capture-fallback.npz"
    shutil.copy(src, dst)
    with np.load(dst) as data:
        hidden_states = data["hidden_states"]
    np.savez_compressed(dst, hidden_states=hidden_states)
    manifest = json.loads(src.with_suffix(".json").read_text(encoding="utf-8"))
    dst.with_suffix(".json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    result = run("replay", "--input", str(dst))
    assert result.returncode == 0, result.stderr
    assert "warning" in result.stderr.lower()
    payload = json.loads(result.stdout)
    assert payload["shape"] == [13, 4, 768]
    assert payload["errors"] == []


def test_export_writes_npz_and_json(tmp_path: Path) -> None:
    out = tmp_path / "export"
    result = run(
        "export",
        "--input",
        str(CAPTURES / "capture-000000.npz"),
        "--output-dir",
        str(out),
    )
    assert result.returncode == 0, result.stderr
    assert (out / "capture-000000.npz").exists()
    assert (out / "capture-000000.json").exists()
    data = np.load(out / "capture-000000.npz")
    assert data["hidden_states"].shape == (13, 10, 768)
    assert (
        data["token_ids"].tolist()
        == json.loads((out / "capture-000000.json").read_text(encoding="utf-8"))[
            "token_ids"
        ]
    )
