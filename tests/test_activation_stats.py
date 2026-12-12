import json

import numpy as np
import pytest

from scripts.activation_stats import analyse
from scripts.verify_activation_stats import effective_rank_eigh


def _write_capture(path, hidden: np.ndarray) -> None:
    layers, seq, hidden_size = hidden.shape
    np.savez(path, hidden_states=hidden, token_ids=np.arange(seq))
    manifest = {
        "model_name": "test/model",
        "text": "test",
        "tokens": ["a", "b", "c"][:seq],
        "token_ids": list(range(seq)),
        "metadata": {
            "model_name": "test/model",
            "num_layers": layers,
            "seq_len": seq,
            "hidden_size": hidden_size,
            "dtype": "float32",
            "device": "cpu",
        },
    }
    path.with_suffix(".json").write_text(json.dumps(manifest), encoding="utf-8")


def test_analyse_is_descriptive_and_finite(tmp_path):
    hidden = np.random.default_rng(0).normal(size=(4, 3, 8)).astype(np.float32)
    capture = tmp_path / "capture.npz"
    _write_capture(capture, hidden)

    result = analyse(capture)

    assert result["status"].startswith("measured")
    assert len(result["layers"]) == 4
    assert result["layers"][0]["is_embedding"] is True
    for row in result["layers"]:
        assert np.isfinite([row["mean"], row["std"], row["effective_rank"]]).all()
        assert 0.0 <= row["effective_rank"] <= 3.0
    assert len(result["consecutive_mean_cosine"]) == 4


def test_effective_rank_matches_svd_path():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(6, 16)).astype(np.float64)
    s = np.linalg.svd(x, compute_uv=False)
    svd_rank = float((s.sum() ** 2) / (s**2).sum())
    assert np.isclose(effective_rank_eigh(x), svd_rank, rtol=1e-6)


def test_analyse_rejects_shape_mismatch(tmp_path):
    hidden = np.zeros((3, 2, 4), dtype=np.float32)
    capture = tmp_path / "bad.npz"
    _write_capture(capture, hidden)
    manifest = json.loads(capture.with_suffix(".json").read_text())
    manifest["metadata"]["seq_len"] = 5
    capture.with_suffix(".json").write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match="does not match"):
        analyse(capture)
