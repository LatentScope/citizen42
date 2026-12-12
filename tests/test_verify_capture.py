import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest


def cli(path, *args):
    return subprocess.run(
        [
            sys.executable,
            Path(__file__).parents[1] / "scripts/verify_capture.py",
            path,
            *args,
        ],
        check=False,
        capture_output=True,
        text=True,
    )


@pytest.fixture
def pair(tmp_path):
    p = tmp_path / "sample.npz"
    arrays = {
        "hidden_states": np.ones((2, 2, 3), dtype=np.float32),
        "token_ids": np.array([0, 1]),
    }
    manifest = {
        "text": "ab",
        "model_name": "tiny",
        "tokens": ["a", "b"],
        "token_ids": [0, 1],
        "metadata": {"num_layers": 2, "seq_len": 2, "hidden_size": 3},
    }
    np.savez_compressed(p, **arrays)
    p.with_suffix(".json").write_text(json.dumps(manifest))
    return p, arrays, manifest


@pytest.mark.parametrize("suffix", [".npz", ".json"])
def test_baseline(pair, suffix):
    p, _, _ = pair
    side = p.with_suffix(".sha256")
    assert cli(p).returncode == 1 and not side.exists()
    assert cli(p, "--record").returncode == 0
    original = side.read_bytes()
    assert hashlib.sha256(p.read_bytes()).hexdigest().encode() in original
    assert cli(p).returncode == 0
    with p.with_suffix(suffix).open("ab") as out:
        out.write(b" ")
    assert cli(p).returncode == 1
    assert cli(p, "--record").returncode == 1
    assert side.read_bytes() == original
    side.write_bytes(b"bad")
    assert cli(p).returncode == 1


@pytest.mark.parametrize(
    "bad",
    [
        "nan",
        "rank",
        "dtype",
        "ids",
        "shape",
        "tokens",
        "missing",
        "object",
        "extra",
        "corrupt",
        "duplicate",
    ],
)
def test_invalid(pair, bad):
    p, a, m = pair
    if bad == "nan":
        a["hidden_states"][0, 0, 0] = np.inf
    if bad == "rank":
        a["hidden_states"] = np.ones((2, 2))
    if bad == "dtype":
        a["token_ids"] = np.array([0.0, 1.0])
    if bad == "ids":
        m["token_ids"] = [False, 1]
    if bad == "shape":
        m["metadata"]["hidden_size"] = 4
    if bad == "tokens":
        m["tokens"] = []
    if bad == "missing":
        del a["token_ids"]
    if bad == "object":
        a["hidden_states"] = np.array([object()])
    if bad == "extra":
        a["unknown"] = np.ones(1)
    np.savez(p, **a)
    if bad == "corrupt":
        p.write_bytes(b"broken")
    text = json.dumps(m)
    if bad == "duplicate":
        text = '{"text":"other",' + text[1:]
    p.with_suffix(".json").write_text(text)
    assert cli(p, "--record").returncode == 1
    assert not p.with_suffix(".sha256").exists()


def test_logits(pair):
    p, a, m = pair
    scores = np.array([0.0, 1.0], dtype=np.float32)
    np.savez(p, **a, logits=scores)
    m["metadata"]["logits"] = True
    m.update(
        next_token_ids=[1],
        logits_shape=[2],
        logits_sha256=hashlib.sha256(scores.tobytes()).hexdigest(),
    )
    p.with_suffix(".json").write_text(json.dumps(m))
    assert cli(p, "--record").returncode == 0
    assert cli(p).returncode == 0
    p.with_suffix(".sha256").unlink()
    np.savez(p, **a, logits=scores + 1)
    assert cli(p, "--record").returncode == 1
