"""Detector simulado: misma interfaz que ArgoDetector, sin torch ni modelo.

Sirve para desarrollar y probar el frontend sin instalar torch ni descargar
el extractor de 1,2 GB. Decodifica el audio de verdad (duración y ventanas
reales), pero las probabilidades son pseudoaleatorias y deterministas: el
mismo archivo siempre da el mismo resultado. NO usar para demostrar el modelo.
"""

from __future__ import annotations

import hashlib
import time
from pathlib import Path

import numpy as np

from .audio import (SEGUNDOS_VENTANA, AudioMuyCorto, ResultadoAnalisis,
                    contar_ventanas, decodificar, validar_duracion)


class DetectorSimulado:
    modo = "simulated"
    dispositivo = "ninguno"
    segundos_ventana = SEGUNDOS_VENTANA

    def info(self) -> dict:
        return {"modo": self.modo, "dispositivo": self.dispositivo, "extractor": None}

    def analizar(self, path: str | Path, aplicar_telefono: bool = True,
                 max_duracion_s: float | None = None) -> ResultadoAnalisis:
        t0 = time.perf_counter()
        onda, sr = decodificar(path)
        duracion = validar_duracion(len(onda), sr, max_duracion_s)
        n = contar_ventanas(len(onda), int(SEGUNDOS_VENTANA * sr))
        if n == 0:
            raise AudioMuyCorto(
                f"El audio dura {duracion:.1f} s; se necesitan al menos "
                f"{SEGUNDOS_VENTANA / 2:.0f} s")

        semilla = int.from_bytes(hashlib.sha256(onda.tobytes()).digest()[:8], "little")
        rng = np.random.default_rng(semilla)
        base = rng.uniform(0.05, 0.95)
        probs = np.clip(base + rng.normal(0, 0.2, n), 0.01, 0.99)
        return ResultadoAnalisis(
            duracion_s=duracion,
            probabilidades=[float(p) for p in probs],
            segundos_ventana=SEGUNDOS_VENTANA,
            tiempo_proceso_s=time.perf_counter() - t0,
        )
