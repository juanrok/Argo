"""Fixtures: la API en modo simulado (sin torch) y audios generados al vuelo."""

from __future__ import annotations

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

SR = 16_000


def escribir_audio(ruta, segundos: float, sr: int = SR, canales: int = 1, formato=None):
    t = np.arange(int(segundos * sr)) / sr
    onda = 0.3 * np.sin(2 * np.pi * 220 * t) + 0.05 * np.random.default_rng(0).normal(size=t.size)
    if canales > 1:
        onda = np.stack([onda] * canales, axis=1)
    sf.write(str(ruta), onda.astype(np.float32), sr, format=formato)
    return ruta


@pytest.fixture
def crear_cliente(tmp_path, monkeypatch):
    """Fábrica de clientes; acepta variables ARGO_* extra."""
    def _crear(**env):
        monkeypatch.setenv("ARGO_SIMULADO", "1")
        monkeypatch.setenv("ARGO_DATA_DIR", str(tmp_path / "data"))
        monkeypatch.delenv("ARGO_API_KEY", raising=False)
        monkeypatch.delenv("ARGO_UMBRAL", raising=False)
        for k, v in env.items():
            monkeypatch.setenv(f"ARGO_{k}", str(v))
        from app.main import app
        return TestClient(app)
    return _crear


@pytest.fixture
def cliente(crear_cliente):
    with crear_cliente() as c:
        yield c


@pytest.fixture
def wav_10s(tmp_path):
    return escribir_audio(tmp_path / "llamada.wav", 10.0)
