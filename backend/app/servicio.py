"""Lógica de decisión: de probabilidades por ventana a un análisis para el analista."""

from __future__ import annotations

from .audio import ResultadoAnalisis


def agregar(probabilidades: list[float], modo: str) -> float:
    """Riesgo de la llamada a partir de sus ventanas.

    mean: promedio (lo que hace entrega_original/infer.py).
    max : peor ventana; detecta mejor llamadas donde solo un tramo es sintético,
          a costa de más falsas alarmas. La elección se justifica en el informe.
    """
    if modo == "max":
        return max(probabilidades)
    return sum(probabilidades) / len(probabilidades)


def construir_segmentos(res: ResultadoAnalisis, umbral: float) -> list[dict]:
    seg = res.segundos_ventana
    return [
        {
            "start_s": round(i * seg, 2),
            "end_s": round(min((i + 1) * seg, res.duracion_s), 2),
            "p_synthetic": round(p, 4),
            "suspicious": p >= umbral,
        }
        for i, p in enumerate(res.probabilidades)
    ]


def evaluar(res: ResultadoAnalisis, umbral: float, agregacion: str) -> dict:
    """Campos de decisión del análisis, con los nombres del contrato del front."""
    p = agregar(res.probabilidades, agregacion)
    return {
        "status": "done",
        "duration_s": round(res.duracion_s, 2),
        "risk_score": round(p * 100, 1),
        "label": "escalate" if p >= umbral else "human",
        "aggregation": agregacion,
        "threshold": umbral,
        "segments": construir_segmentos(res, umbral),
        "processing_time_s": round(res.tiempo_proceso_s, 3),
    }
