"""Pruebas de la API en modo simulado. Correr desde backend/: pytest"""

from __future__ import annotations

import pytest

from tests.conftest import escribir_audio


def subir(cliente, ruta, note=None, **kw):
    data = {"note": note} if note is not None else {}
    with open(ruta, "rb") as f:
        return cliente.post("/analyses", files={"file": (ruta.name, f)}, data=data, **kw)


def error_de(r):
    assert set(r.json()) == {"error"}, r.text
    return r.json()["error"]["code"]


# --- contrato con frontend/lib/api.ts (AnalysisSchema de zod) ---------------
CAMPOS_ZOD = {"id", "created_at", "filename", "status", "duration_s", "risk_score",
              "label", "aggregation", "threshold", "model_version", "segments",
              "note", "error"}
CAMPOS_SEGMENTO = {"start_s", "end_s", "p_synthetic", "suspicious"}


def cumple_zod(a: dict) -> None:
    """Replica las reglas de AnalysisSchema; si falla aquí, falla en el front."""
    assert CAMPOS_ZOD <= set(a)
    assert isinstance(a["id"], str) and isinstance(a["created_at"], str)
    assert a["status"] in {"pending", "processing", "done", "error"}
    assert a["label"] in {"human", "escalate", None}
    assert a["aggregation"] in {"mean", "max", None}
    assert a["risk_score"] is None or 0 <= a["risk_score"] <= 100
    assert isinstance(a["note"], str)
    assert a["error"] is None or set(a["error"]) == {"code", "message"}
    for s in a["segments"]:
        assert set(s) == CAMPOS_SEGMENTO
        assert 0 <= s["p_synthetic"] <= 1 and isinstance(s["suspicious"], bool)


# ---------------------------------------------------------------------------
def test_health(cliente):
    r = cliente.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "model_loaded": True, "mode": "simulated",
                        "device": "ninguno", "error": None}


def test_info_modelo(cliente):
    d = cliente.get("/model").json()
    assert d["threshold"] == d["metrics"]["umbral"]["valor"]   # el umbral sale de metricas.json
    assert d["aggregation"] == "mean"
    assert {".wav", ".mp3", ".ogg"} <= set(d["formats"])
    assert d["max_file_mb"] == 25
    assert d["metrics"]["version_modelo"] == d["version"]


def test_crear_analisis_cumple_contrato(cliente, wav_10s):
    r = subir(cliente, wav_10s)
    assert r.status_code == 201, r.text
    a = r.json()
    cumple_zod(a)
    assert a["status"] == "done" and a["error"] is None     # síncrono: el front no consulta
    assert a["filename"] == "llamada.wav"
    assert a["created_at"].endswith("Z")
    assert a["duration_s"] == 10.0
    assert a["note"] == ""
    assert a["mode"] == "simulated"
    # 10 s -> tramos de 4 + 4 + 2 (el último, de 2 s, se conserva)
    assert [(s["start_s"], s["end_s"]) for s in a["segments"]] == [(0, 4), (4, 8), (8, 10)]
    assert a["label"] == ("escalate" if a["risk_score"] >= a["threshold"] * 100 else "human")
    for s in a["segments"]:
        assert s["suspicious"] == (s["p_synthetic"] >= a["threshold"])
    assert a["audio_url"] == f"/analyses/{a['id']}/audio"
    assert "notice" in a


def test_nota_al_subir(cliente, wav_10s):
    assert subir(cliente, wav_10s, note="pide cambio de celular").json()["note"] == \
        "pide cambio de celular"


def test_mismo_audio_mismo_resultado(cliente, wav_10s):
    a, b = subir(cliente, wav_10s).json(), subir(cliente, wav_10s).json()
    assert a["risk_score"] == b["risk_score"] and a["id"] != b["id"]


def test_estereo_y_otra_frecuencia(cliente, tmp_path):
    r = subir(cliente, escribir_audio(tmp_path / "estereo.wav", 6.0, sr=44_100, canales=2))
    assert r.status_code == 201, r.text
    assert len(r.json()["segments"]) == 2


@pytest.mark.parametrize("ext,formato", [(".ogg", "OGG"), (".flac", "FLAC"), (".mp3", "MP3")])
def test_otros_formatos(cliente, tmp_path, ext, formato):
    assert subir(cliente, escribir_audio(tmp_path / f"nota{ext}", 5.0,
                                         formato=formato)).status_code == 201


def test_audio_muy_corto(cliente, tmp_path):
    r = subir(cliente, escribir_audio(tmp_path / "corto.wav", 1.0))
    assert r.status_code == 422 and error_de(r) == "audio_too_short"
    assert "2 segundos" in r.json()["error"]["message"]


def test_formato_no_soportado(cliente, tmp_path):
    ruta = tmp_path / "notas.txt"
    ruta.write_text("no soy audio")
    r = subir(cliente, ruta)
    assert r.status_code == 415 and error_de(r) == "unsupported_format"


def test_archivo_corrupto_y_vacio(cliente, tmp_path):
    roto = tmp_path / "roto.wav"
    roto.write_bytes(b"RIFF....esto no es un wav")
    r = subir(cliente, roto)
    assert r.status_code == 422 and error_de(r) == "invalid_audio"

    vacio = tmp_path / "vacio.wav"
    vacio.write_bytes(b"")
    r = subir(cliente, vacio)
    assert r.status_code == 422 and error_de(r) == "empty_file"


def test_falta_el_archivo(cliente):
    r = cliente.post("/analyses", data={"note": "x"})
    assert r.status_code == 422 and error_de(r) == "missing_file"


def test_limites(crear_cliente, tmp_path):
    with crear_cliente(MAX_DURACION_S=5, MAX_MB=0.5) as c:
        r = subir(c, escribir_audio(tmp_path / "largo.wav", 8.0))
        assert r.status_code == 413 and error_de(r) == "audio_too_long"
        r = subir(c, escribir_audio(tmp_path / "pesado.wav", 4.0, sr=48_000, canales=2))
        assert r.status_code == 413 and error_de(r) == "file_too_large"
        assert c.get("/analyses").json()["total"] == 0   # no deja análisis ni audios a medias


def test_historial_detalle_nota_audio_y_borrado(cliente, wav_10s):
    ids = [subir(cliente, wav_10s).json()["id"] for _ in range(3)]

    lista = cliente.get("/analyses", params={"limit": 2}).json()
    assert lista["total"] == 3 and len(lista["items"]) == 2
    assert lista["items"][0]["id"] == ids[-1]            # más reciente primero
    assert "segments" not in lista["items"][0]            # el resumen es liviano

    aid = ids[0]
    cumple_zod(cliente.get(f"/analyses/{aid}").json())

    r = cliente.patch(f"/analyses/{aid}", json={"note": "escalado a devolución de llamada"})
    assert r.status_code == 200 and r.json()["note"] == "escalado a devolución de llamada"
    assert cliente.get(f"/analyses/{aid}").json()["note"] == "escalado a devolución de llamada"

    audio = cliente.get(f"/analyses/{aid}/audio")
    assert audio.status_code == 200
    assert audio.headers["content-type"].startswith("audio/")
    assert audio.content == wav_10s.read_bytes()

    assert cliente.delete(f"/analyses/{aid}").status_code == 204
    r = cliente.get(f"/analyses/{aid}")
    assert r.status_code == 404 and error_de(r) == "not_found"
    assert cliente.get(f"/analyses/{aid}/audio").status_code == 404
    assert cliente.get("/analyses").json()["total"] == 2


def test_analisis_inexistente(cliente):
    assert error_de(cliente.get("/analyses/no-existe")) == "not_found"
    assert cliente.patch("/analyses/no-existe", json={"note": "x"}).status_code == 404
    assert cliente.delete("/analyses/no-existe").status_code == 404
    assert error_de(cliente.get("/ruta/inventada")) == "http_404"


def test_nota_demasiado_larga(cliente, wav_10s):
    aid = subir(cliente, wav_10s).json()["id"]
    r = cliente.patch(f"/analyses/{aid}", json={"note": "x" * 2001})
    assert r.status_code == 422 and error_de(r) == "note_too_long"


def test_api_key(crear_cliente, wav_10s):
    with crear_cliente(API_KEY="secreta") as c:
        assert c.get("/health").status_code == 200                  # salud siempre abierta
        r = c.get("/analyses")
        assert r.status_code == 401 and error_de(r) == "unauthorized"
        assert c.get("/analyses", headers={"X-API-Key": "mala"}).status_code == 401
        r = subir(c, wav_10s, headers={"X-API-Key": "secreta"})
        assert r.status_code == 201
        # para <audio src="..."> el front puede pasar la clave por query
        aid = r.json()["id"]
        assert c.get(f"/analyses/{aid}/audio", params={"api_key": "secreta"}).status_code == 200


def test_cors_para_el_front(cliente):
    r = cliente.options("/analyses", headers={
        "Origin": "http://localhost:3000", "Access-Control-Request-Method": "POST"})
    assert r.headers.get("access-control-allow-origin") == "http://localhost:3000"


def test_umbral_por_entorno(crear_cliente):
    with crear_cliente(UMBRAL="0.3") as c:
        assert c.get("/model").json()["threshold"] == 0.3
