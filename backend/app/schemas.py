"""Esquemas de la API. Siguen el contrato del frontend (frontend/lib/api.ts).

Los campos de `Analysis` son exactamente los que valida el zod del front;
los extras (mode, processing_time_s, audio_url, notice) los ignora zod y
quedan disponibles para el historial y la reproducción.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

NOTICE = ("Argo solo recomienda escalar a una verificación adicional; no debe "
          "usarse para negar un servicio por sí solo.")


class Segment(BaseModel):
    start_s: float
    end_s: float
    p_synthetic: float = Field(ge=0, le=1, description="P(sintético) del tramo de 4 s")
    suspicious: bool = Field(description="p_synthetic >= threshold")


class ErrorDetail(BaseModel):
    code: str
    message: str = Field(description="Texto en español, listo para mostrar al usuario")


class ErrorResponse(BaseModel):
    error: ErrorDetail


class AnalysisSummary(BaseModel):
    id: str
    created_at: str = Field(description="ISO 8601 UTC")
    filename: str
    status: Literal["pending", "processing", "done", "error"]
    duration_s: float | None
    risk_score: float | None = Field(description="0 a 100")
    label: Literal["human", "escalate"] | None
    note: str


class Analysis(AnalysisSummary):
    aggregation: Literal["mean", "max"] | None
    threshold: float | None = Field(description="Umbral de probabilidad, 0 a 1")
    model_version: str | None
    segments: list[Segment]
    error: ErrorDetail | None = None
    # extras (fuera del esquema zod del front)
    mode: Literal["real", "simulated"]
    processing_time_s: float
    audio_url: str = Field(description="Ruta relativa del audio original")
    notice: str = NOTICE


class AnalysisList(BaseModel):
    total: int
    items: list[AnalysisSummary]


class NoteUpdate(BaseModel):
    note: str = Field(max_length=2000)


class Health(BaseModel):
    status: Literal["ok", "degraded"]
    model_loaded: bool
    mode: Literal["real", "simulated"] | None
    device: str | None
    error: str | None = None


class ModelInfo(BaseModel):
    version: str
    mode: Literal["real", "simulated"] | None
    threshold: float = Field(description="0 a 1")
    aggregation: Literal["mean", "max"]
    phone_channel: bool
    window_s: float
    formats: list[str]
    max_duration_s: float
    max_file_mb: float
    metrics: dict
    notice: str = NOTICE
