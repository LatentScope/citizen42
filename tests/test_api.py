"""Tests for the LatentScope API surface (LS-010).

The model is stubbed so these tests exercise the HTTP contract and capture
writing without downloading weights or needing a GPU.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from fastapi.testclient import TestClient

from citizen42 import api


class FakeModel:
    name_or_path = "fake/model"
    config = type("Config", (), {"_name_or_path": "fake/model"})()

    def parameters(self):
        return iter([type("P", (), {"dtype": "float32", "device": "cpu"})()])

    def __call__(self, input_ids=None, output_hidden_states=True):
        seq = input_ids.shape[1]
        layers = 3
        hidden = 8
        return type(
            "Out",
            (),
            {
                "hidden_states": [
                    torch.zeros((seq, hidden), dtype=torch.float32) + layer
                    for layer in range(layers)
                ]
            },
        )()


class FakeTokenizer:
    pad_token = None
    eos_token = "</s>"

    def __call__(self, text, return_tensors="pt", truncation=True):
        seq = len(text.split()) + 1
        import torch

        return {"input_ids": torch.zeros((1, seq), dtype=torch.long)}

    def convert_ids_to_tokens(self, ids):
        return [f"tok{i}" for i in ids]


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setattr(api, "DEFAULT_CAPTURE_DIR", tmp_path / "captures")
    monkeypatch.setattr(api, "DEFAULT_MODEL", "fake/model")
    monkeypatch.setattr(
        api.ModelState,
        "get",
        lambda self, model_name: (FakeModel(), FakeTokenizer()),
    )
    api.state = api.ModelState()
    return TestClient(api.app)


def test_health_reports_not_loaded(client: TestClient) -> None:
    response = client.get("/api/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is False


def test_capture_writes_npz_and_manifest(client: TestClient, tmp_path: Path) -> None:
    response = client.post("/api/capture", json={"text": "hello world"})
    assert response.status_code == 200
    body = response.json()
    assert body["model_name"] == "fake/model"
    assert body["shape"] == [3, 3, 8]
    assert body["num_tokens"] == 3
    assert Path(body["output"]).exists()
    assert Path(body["manifest"]).exists()

    manifest = json.loads(Path(body["manifest"]).read_text(encoding="utf-8"))
    assert manifest["text"] == "hello world"
    assert manifest["metadata"]["num_layers"] == 3


def test_capture_rejects_empty_text(client: TestClient) -> None:
    # The Pydantic model requires a non-empty string; whitespace-only text is
    # rejected by the capture function itself.
    response = client.post("/api/capture", json={"text": ""})
    assert response.status_code == 422


def test_capture_404_for_unknown_stem(client: TestClient) -> None:
    response = client.get("/api/capture/does-not-exist")
    assert response.status_code == 404


def test_captures_list_grows_after_capture(client: TestClient) -> None:
    initial = client.get("/api/captures").json()["captures"]
    assert initial == []
    client.post("/api/capture", json={"text": "first text"})
    listed = client.get("/api/captures").json()["captures"]
    assert len(listed) == 1
    assert listed[0]["num_tokens"] == 3


def test_index_serves_page(client: TestClient) -> None:
    response = client.get("/")
    assert response.status_code == 200
    assert "citizen42" in response.text
    assert "Residual-stream norm by layer" in response.text


def test_capture_preview_returns_norms(client: TestClient) -> None:
    captured = client.post("/api/capture", json={"text": "first text"}).json()
    stem = captured["output"].rstrip("/").split("/")[-1].removesuffix(".npz")
    response = client.get(f"/api/capture/{stem}/preview")
    assert response.status_code == 200
    data = response.json()
    assert data["shape"][1] == len(data["tokens"])
    assert data["shape"][0] == len(data["norms"])
    assert data["shape"][1] == len(data["norms"][0])
    assert all(len(row) == data["shape"][1] for row in data["norms"])


def test_capture_preview_missing(client: TestClient) -> None:
    assert client.get("/api/capture/does-not-exist/preview").status_code == 404
