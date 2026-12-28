import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from citizen42.capture import load_capture
from scripts.verify_capture import validate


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


@pytest.fixture
def scorable(pair):
    p, arrays, manifest = pair
    scores = np.array([0.0, 1.0], dtype=np.float32)
    arrays["logits"] = scores
    manifest.update(
        next_token_ids=[1],
        logits_shape=[2],
        logits_sha256=hashlib.sha256(scores.tobytes()).hexdigest(),
        prompts=[{"text": "ab", "token_ids": [0, 1]}],
    )
    manifest["metadata"].update(
        provenance_version=1,
        model_name="tiny",
        tokenizer_name="words",
        model_revision="0123456789abcdef" * 2 + "01234567",
        tokenizer_revision="abcdef0123456789" * 2 + "abcdef01",
        dtype="torch.float32",
        device="cpu",
        logits=True,
        logits_source="outputs.logits",
        logits_position=1,
    )
    np.savez(p, **arrays)
    p.with_suffix(".json").write_text(json.dumps(manifest))
    return pair


def test_strict_checks_existing_baseline(scorable):
    p, arrays, manifest = scorable
    assert cli(p, "--strict").returncode == 1
    assert not p.with_suffix(".sha256").exists()
    assert cli(p, "--strict", "--record").returncode == 0
    assert cli(p, "--strict").returncode == 0
    # Even internally consistent replacements must fail verification.
    raw = p.with_suffix(".json").read_bytes()
    manifest["metadata"]["model_revision"] = manifest["metadata"]["tokenizer_revision"]
    p.with_suffix(".json").write_text(json.dumps(manifest))
    assert "SHA-256 mismatch" in cli(p, "--strict").stderr
    p.with_suffix(".json").write_bytes(raw)
    arrays["hidden_states"][0, 0, 0] += 1
    np.savez(p, **arrays)
    assert "SHA-256 mismatch" in cli(p, "--strict").stderr


def test_legacy_logits_replay_but_cannot_score(scorable):
    p, _, m = scorable
    del m["prompts"]
    for key in (
        "provenance_version",
        "model_revision",
        "tokenizer_name",
        "tokenizer_revision",
        "logits_source",
        "logits_position",
    ):
        del m["metadata"][key]
    p.with_suffix(".json").write_text(json.dumps(m))
    assert load_capture(p).prompts == [{"text": "ab", "token_ids": [0, 1]}]
    assert cli(p, "--record").returncode == cli(p).returncode == 0
    result = cli(p, "--strict")
    assert result.returncode == 1 and "provenance_version" in result.stderr


@pytest.mark.parametrize(
    "field",
    [
        "provenance_version",
        "model_name",
        "tokenizer_name",
        "model_revision",
        "tokenizer_revision",
        "dtype",
        "device",
        "logits_source",
        "logits_position",
        "prompts",
    ],
)
def test_strict_requires_each_provenance_field(scorable, field):
    p, _, m = scorable
    del (m if field == "prompts" else m["metadata"])[field]
    with pytest.raises(ValueError, match=field):
        validate(p.read_bytes(), json.dumps(m).encode(), strict=True)


@pytest.mark.parametrize(
    ("field", "bad"),
    [
        ("provenance_version", True),
        ("provenance_version", 2),
        ("model_name", "model"),
        ("tokenizer_name", "  "),
        ("tokenizer_name", "unknown"),
        ("model_revision", "main"),
        ("tokenizer_revision", None),
        ("model_revision", "0" * 40),
        ("tokenizer_revision", "g" * 40),
        ("tokenizer_revision", "1234567"),
        ("dtype", "float123"),
        ("dtype", []),
        ("device", "cuda:-1"),
        ("device", "meta"),
        ("device", None),
        ("logits_position", True),
        ("logits_position", 0),
        ("logits_source", "probabilities"),
    ],
)
def test_strict_rejects_bad_provenance(scorable, field, bad):
    p, _, m = scorable
    m["metadata"][field] = bad
    if field == "model_name":
        m[field] = bad
    with pytest.raises(ValueError, match=field):
        validate(p.read_bytes(), json.dumps(m).encode(), strict=True)


def test_strict_requires_logits(scorable):
    p, a, m = scorable
    del a["logits"]
    np.savez(p, **a)
    for key in ("logits_shape", "logits_sha256", "next_token_ids"):
        del m[key]
    m["metadata"]["logits"] = False
    del m["metadata"]["logits_position"], m["metadata"]["logits_source"]
    raw = json.dumps(m).encode()
    validate(p.read_bytes(), raw)
    with pytest.raises(ValueError, match="logits"):
        validate(p.read_bytes(), raw, strict=True)


@pytest.mark.parametrize(
    "field", ["hidden_states", "logits", "token_ids", "logits_sha256", "next_token_ids"]
)
def test_strict_checks_data_before_recording(scorable, field):
    p, a, m = scorable
    if field in ("hidden_states", "logits"):
        a[field].flat[0] = np.nan if field == "logits" else np.inf
    elif field == "token_ids":
        a[field][1] = m["token_ids"][1] = m["prompts"][0]["token_ids"][1] = 2
    elif field == "logits_sha256":
        a["logits"] += 1
    else:
        m[field] = [0]
    np.savez(p, **a)
    with pytest.raises(ValueError, match=field):
        validate(p.read_bytes(), json.dumps(m).encode(), strict=True)
