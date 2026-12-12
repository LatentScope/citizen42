"""Tests for scripts/inspect_captures.py (LS-012 Tensor Explorer)."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "inspect_captures.py"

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


def test_inspect_both_captures_exit_zero() -> None:
    result = run()
    assert result.returncode == 0, result.stderr
    assert "captures_inspected" in result.stdout
    assert "capture-000000.npz" in result.stdout


def test_inspect_json_shape_and_provenance(tmp_path: Path) -> None:
    out_dir = tmp_path / "captures"
    out_dir.mkdir()
    shutil.copy(CAPTURES / "capture-000000.npz", out_dir)
    shutil.copy(CAPTURES / "capture-000000.json", out_dir)
    result = run("--json", str(out_dir))
    assert result.returncode == 0, result.stderr
    document = json.loads(result.stdout)
    capture = document["captures"][0]
    assert capture["shape"] == [13, 10, 768]
    assert capture["finite"] is True
    assert capture["provenance"]["manifest_fields"]
    assert len(capture["per_layer"]) == 13
    # layer 0 is the embedding: its statistics must not be all-zero
    assert capture["per_layer"][0]["mean_abs"] > 0.0
    # per-layer ordering follows tensor layer order
    assert [layer["layer"] for layer in capture["per_layer"]] == list(range(13))
    assert document["summary"]["captures_ok"] == 1


def test_inspect_rejects_token_id_length_mismatch(tmp_path: Path) -> None:
    src = CAPTURES / "capture-000001.npz"
    dst_npz = tmp_path / "capture-bad.npz"
    shutil.copy(src, dst_npz)
    manifest = json.loads(src.with_suffix(".json").read_text(encoding="utf-8"))
    manifest["token_ids"] = manifest["token_ids"][:-1]
    dst_npz.with_suffix(".json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    result = run("--json", str(dst_npz))
    assert result.returncode != 0
    document = json.loads(result.stdout)
    assert document["captures"][0]["errors"]
    assert "token_ids" in document["captures"][0]["errors"][0]
    assert document["summary"]["failed"] == ["capture-bad.npz"]


def test_inspect_rejects_manifest_token_id_value_mismatch(tmp_path: Path) -> None:
    src = CAPTURES / "capture-000001.npz"
    dst_npz = tmp_path / "capture-bad-value.npz"
    shutil.copy(src, dst_npz)
    manifest = json.loads(src.with_suffix(".json").read_text(encoding="utf-8"))
    token_ids = list(manifest["token_ids"])
    token_ids[0] = (int(token_ids[0]) + 1) % 100000
    manifest["token_ids"] = token_ids
    dst_npz.with_suffix(".json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    result = run("--json", str(dst_npz))
    assert result.returncode != 0
    document = json.loads(result.stdout)
    assert "token_ids" in document["captures"][0]["errors"][0]
    assert document["summary"]["failed"] == ["capture-bad-value.npz"]


def test_inspect_rejects_non_finite_values(tmp_path: Path) -> None:
    src = CAPTURES / "capture-000001.npz"
    dst_npz = tmp_path / "capture-nan.npz"
    data = np.load(src)
    states = data["hidden_states"].copy()
    states[0, 0, 0] = np.nan
    np.savez_compressed(dst_npz, hidden_states=states, token_ids=data["token_ids"])
    manifest = json.loads(src.with_suffix(".json").read_text(encoding="utf-8"))
    dst_npz.with_suffix(".json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    result = run("--json", str(dst_npz))
    assert result.returncode != 0
    document = json.loads(result.stdout)
    assert document["captures"][0]["finite"] is False
    assert "non-finite" in document["captures"][0]["errors"][0]


def test_inspect_rejects_manifest_seq_len_mismatch(tmp_path: Path) -> None:
    src = CAPTURES / "capture-000001.npz"
    dst_npz = tmp_path / "capture-manifest.npz"
    shutil.copy(src, dst_npz)
    manifest = json.loads(src.with_suffix(".json").read_text(encoding="utf-8"))
    manifest["metadata"]["seq_len"] = 99
    dst_npz.with_suffix(".json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    result = run("--json", str(dst_npz))
    assert result.returncode != 0
    document = json.loads(result.stdout)
    assert "manifest seq_len" in document["captures"][0]["errors"][0]


def test_inspect_missing_manifest_reports_error(tmp_path: Path) -> None:
    dst_npz = tmp_path / "orphan.npz"
    data = np.load(CAPTURES / "capture-000001.npz")
    np.savez_compressed(
        dst_npz, hidden_states=data["hidden_states"], token_ids=data["token_ids"]
    )
    result = run("--json", str(dst_npz))
    assert result.returncode != 0
    document = json.loads(result.stdout)
    assert document["captures"][0]["errors"]
    assert document["summary"]["captures_ok"] == 0


def test_inspect_unknown_path_exits_two(tmp_path: Path) -> None:
    result = run("--json", str(tmp_path / "nothing.npz"))
    # A nonexistent single path is a usage error: the script exits 2 and reports
    # an empty document rather than a fabricated capture.
    assert result.returncode == 2
    document = json.loads(result.stdout)
    assert document["summary"]["captures_inspected"] == 0
    assert document["captures"] == []
