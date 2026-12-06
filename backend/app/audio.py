"""Lectura de audio y utilidades comunes a los detectores (solo numpy).

La decodificación usa soundfile (libsndfile: wav, mp3, ogg, flac). Si el
formato no lo soporta y hay ffmpeg instalado (como en la imagen Docker), se
usa ffmpeg como respaldo, lo que añade m4a, webm, aac y opus.
"""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf

SR_MODELO = 16_000          # wav2vec 2.0 espera 16 kHz
SEGUNDOS_VENTANA = 4.0      # igual que en el entrenamiento
FRACCION_MIN_ULTIMA = 0.5   # la última ventana se descarta si dura menos de 2 s

FORMATOS_BASE = {".wav", ".mp3", ".ogg", ".flac"}
FORMATOS_FFMPEG = {".m4a", ".webm", ".aac", ".opus"}


class AudioInvalido(ValueError):
    """El archivo no se pudo leer como audio."""


class AudioMuyCorto(AudioInvalido):
    """No alcanza para una ventana de análisis."""


class DuracionExcedida(AudioInvalido):
    """Supera la duración máxima permitida."""


@dataclass
class ResultadoAnalisis:
    duracion_s: float
    probabilidades: list[float]      # P(sintético) por ventana, en orden
    segundos_ventana: float
    tiempo_proceso_s: float


def ffmpeg_disponible() -> bool:
    return shutil.which("ffmpeg") is not None


def formatos_soportados() -> list[str]:
    fmts = set(FORMATOS_BASE)
    if ffmpeg_disponible():
        fmts |= FORMATOS_FFMPEG
    return sorted(fmts)


def decodificar(path: str | Path) -> tuple[np.ndarray, int]:
    """Devuelve (onda mono float32 en [-1, 1], frecuencia de muestreo)."""
    try:
        datos, sr = sf.read(str(path), dtype="float32", always_2d=True)
        onda = datos.mean(axis=1)            # mezcla a mono, como en el entrenamiento
    except Exception as error_sf:            # formato no soportado por libsndfile
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg is None:
            raise AudioInvalido(f"No se pudo leer el audio: {error_sf}") from error_sf
        proc = subprocess.run(
            [ffmpeg, "-v", "error", "-i", str(path), "-f", "f32le", "-ac", "1",
             "-ar", str(SR_MODELO), "-"],
            capture_output=True, timeout=120, check=False)
        if proc.returncode != 0 or not proc.stdout:
            detalle = proc.stderr.decode(errors="ignore").strip()[:200]
            raise AudioInvalido(f"No se pudo leer el audio: {detalle}") from error_sf
        onda, sr = np.frombuffer(proc.stdout, dtype=np.float32).copy(), SR_MODELO

    if onda.size == 0:
        raise AudioInvalido("El archivo no contiene audio")
    return onda, int(sr)


def validar_duracion(n_muestras: int, sr: int, max_duracion_s: float | None) -> float:
    duracion = n_muestras / sr
    if max_duracion_s and duracion > max_duracion_s:
        raise DuracionExcedida(
            f"El audio dura {duracion:.0f} s y el máximo es {max_duracion_s:.0f} s")
    return duracion


def contar_ventanas(n_muestras: int, muestras_ventana: int) -> int:
    """Número de ventanas con la misma regla del entrenamiento."""
    completas, resto = divmod(n_muestras, muestras_ventana)
    return completas + (1 if resto >= FRACCION_MIN_ULTIMA * muestras_ventana else 0)
