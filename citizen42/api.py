"""Local capture API. The first request for a model loads its weights."""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from .capture import capture, load_capture, save_capture  # noqa: F401 - preserve api.load_capture
from .model import load_gpt2

DEFAULT_MODEL = os.environ.get("CITIZEN42_MODEL") or os.environ.get(
    "LATENTSCOPE_MODEL", "openai-community/gpt2"
)
DEFAULT_CAPTURE_DIR = Path(
    os.environ.get("CITIZEN42_CAPTURE_DIR")
    or os.environ.get("LATENTSCOPE_CAPTURE_DIR", "artifacts/captures")
)


class CaptureRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=4096)
    model: str | None = None


class CaptureResponse(BaseModel):
    model_name: str
    output: str
    manifest: str
    shape: list[int]
    num_tokens: int


class ModelState:
    """Single loaded model/tokenizer pair, loaded lazily on first request."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._model: Any = None
        self._tokenizer: Any = None
        self._model_name: str | None = None

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def get(self, model_name: str) -> tuple[Any, Any]:
        with self._lock:
            if self._model is None or self._model_name != model_name:
                self._model, self._tokenizer = load_gpt2(model_name)
                self._model_name = model_name
            return self._model, self._tokenizer


state = ModelState()

app = FastAPI(title="Citizen42", version="0.1.0")


@app.get("/")
def index() -> FileResponse:
    return FileResponse(Path(__file__).resolve().parent.parent / "web" / "index.html")


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {"status": "ok", "model_loaded": state.loaded, "model": state._model_name}


@app.post("/api/capture", response_model=CaptureResponse)
def capture_endpoint(request: CaptureRequest) -> JSONResponse:
    model_name = request.model or DEFAULT_MODEL
    model, tokenizer = state.get(model_name)
    try:
        result = capture(request.text, model, tokenizer)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    capture_dir = DEFAULT_CAPTURE_DIR
    capture_dir.mkdir(parents=True, exist_ok=True)
    stem = f"capture-{len(list(capture_dir.glob('capture-*.npz'))):06d}"
    npz_path = capture_dir / f"{stem}.npz"
    manifest_path = npz_path.with_suffix(".json")
    save_capture(result, npz_path)

    payload = CaptureResponse(
        model_name=result.model_name,
        output=str(npz_path),
        manifest=str(manifest_path),
        shape=list(result.hidden_states.shape),
        num_tokens=len(result.token_ids),
    )
    return JSONResponse(json.loads(payload.model_dump_json()))


@app.get("/api/capture/{stem}/preview")
def capture_preview(stem: str) -> JSONResponse:
    """Return token labels and per-layer per-token L2 norms for a capture."""
    npz_path = DEFAULT_CAPTURE_DIR / f"{stem}.npz"
    manifest_path = DEFAULT_CAPTURE_DIR / f"{stem}.json"
    if not npz_path.exists() or not manifest_path.exists():
        raise HTTPException(status_code=404, detail="capture not found")
    with np.load(npz_path) as data:
        hidden = data["hidden_states"]
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    norms = np.linalg.norm(hidden, axis=2)
    return JSONResponse(
        {
            "stem": stem,
            "model_name": manifest["model_name"],
            "text": manifest["text"],
            "tokens": manifest["tokens"],
            "shape": [int(v) for v in hidden.shape],
            "norms": [[round(float(v), 3) for v in row] for row in norms],
        }
    )


@app.get("/api/capture/{stem}")
def get_capture(stem: str) -> JSONResponse:
    """Return the manifest for a capture; numerical data is the NPZ file."""
    manifest_path = DEFAULT_CAPTURE_DIR / f"{stem}.json"
    if not manifest_path.exists():
        raise HTTPException(status_code=404, detail="capture not found")
    return JSONResponse(json.loads(manifest_path.read_text(encoding="utf-8")))


@app.get("/api/captures")
def list_captures() -> JSONResponse:
    """List manifests in the capture directory, oldest first."""
    entries = []
    for manifest in sorted(DEFAULT_CAPTURE_DIR.glob("capture-*.json")):
        try:
            data = json.loads(manifest.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        entries.append(
            {
                "stem": manifest.stem,
                "model_name": data.get("model_name"),
                "num_tokens": len(data.get("token_ids", [])),
                "metadata": data.get("metadata"),
                "text": data.get("text", "")[:200],
            }
        )
    return JSONResponse({"captures": entries})
