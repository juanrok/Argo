"""Configuración del backend, leída de variables de entorno con prefijo ARGO_.

Ver `.env.example` para la lista completa. El umbral de decisión se toma, en
este orden, de ARGO_UMBRAL, del campo umbral.valor de modelo/metricas.json, o
0.5. Así el informe de métricas solo tiene que actualizar metricas.json para
que el backend use el punto de operación elegido.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent  # carpeta backend/


def _env(nombre: str, defecto: str = "") -> str:
    return os.environ.get(f"ARGO_{nombre}", defecto).strip()


def _bool(valor: str) -> bool:
    return valor.lower() in {"1", "true", "si", "sí", "yes", "on"}


def _ruta(valor: str) -> Path:
    p = Path(valor)
    return p if p.is_absolute() else (BASE_DIR / p)


@dataclass(frozen=True)
class Config:
    modelo_path: Path
    metricas_path: Path
    data_dir: Path
    umbral: float                 # probabilidad 0-1 a partir de la cual se escala
    agregacion: str               # "mean" o "max": cómo se pasa de ventanas a llamada
    aplicar_telefono: bool        # canal telefónico simulado (el modelo se entrenó con él)
    api_key: str                  # vacío = sin autenticación
    cors_origins: list[str]
    max_duracion_s: float
    max_mb: float
    lote_ventanas: int
    dispositivo: str | None       # "cuda", "cpu" o None (automático)
    simulado: bool                # detector falso, sin torch (para desarrollo del front)

    @property
    def metricas(self) -> dict:
        try:
            return json.loads(self.metricas_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}


def cargar_config() -> Config:
    metricas_path = _ruta(_env("METRICAS_PATH", "modelo/metricas.json"))

    umbral_txt = _env("UMBRAL")
    if umbral_txt:
        umbral = float(umbral_txt)
    else:
        try:
            datos = json.loads(metricas_path.read_text(encoding="utf-8"))
            umbral = float(datos["umbral"]["valor"])
        except (OSError, KeyError, TypeError, ValueError):
            umbral = 0.5
    if not 0.0 < umbral < 1.0:
        raise ValueError(f"ARGO_UMBRAL debe estar entre 0 y 1, no {umbral}")

    agregacion = _env("AGREGACION", "mean").lower()
    if agregacion not in {"mean", "max"}:
        raise ValueError("ARGO_AGREGACION debe ser 'mean' o 'max'")

    origins = [o.strip() for o in _env("CORS_ORIGINS", "http://localhost:3000").split(",")
               if o.strip()]

    return Config(
        modelo_path=_ruta(_env("MODELO_PATH", "modelo/argo_clf.pt")),
        metricas_path=metricas_path,
        data_dir=_ruta(_env("DATA_DIR", "data")),
        umbral=umbral,
        agregacion=agregacion,
        aplicar_telefono=_bool(_env("APLICAR_TELEFONO", "1")),
        api_key=_env("API_KEY"),
        cors_origins=origins,
        max_duracion_s=float(_env("MAX_DURACION_S", "180")),
        max_mb=float(_env("MAX_MB", "25")),
        lote_ventanas=int(_env("LOTE_VENTANAS", "8")),
        dispositivo=_env("DISPOSITIVO") or None,
        simulado=_bool(_env("SIMULADO", "0")),
    )
