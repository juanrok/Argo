"""Comprueba que el detector del backend da lo mismo que la entrega original.

Compara app/detector.py contra entrenamiento/entrega_original/infer.py sobre
los audios dados, en fp32 (sin fp16) para que la comparación sea exacta.

    python scripts/verificar_paridad.py audio1.wav audio2.mp3 ...
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio

BACKEND = Path(__file__).resolve().parents[1]
ORIGINAL = BACKEND.parent / "entrenamiento" / "entrega_original"
sys.path[:0] = [str(BACKEND), str(ORIGINAL)]

from app.detector import ArgoDetector  # noqa: E402


def _cargar_con_soundfile(path, *a, **k):
    """torchaudio>=2.9 ya no decodifica solo; mismo formato de salida [C, N]."""
    datos, sr = sf.read(str(path), dtype="float32", always_2d=True)
    return torch.from_numpy(datos.T.copy()), sr


def main(audios: list[str]) -> int:
    torchaudio.load = _cargar_con_soundfile
    from infer import ArgoDetector as DetectorOriginal

    ckpt = BACKEND / "modelo" / "argo_clf.pt"
    original = DetectorOriginal(str(ckpt), device="cpu")
    nuevo = ArgoDetector(ckpt, dispositivo="cpu", lote_ventanas=3)

    ok = True
    for a in audios:
        p_orig = original._probs(a, apply_phone=True)
        p_nuevo = np.array(nuevo.analizar(a).probabilidades)
        dif = float(np.abs(p_orig - p_nuevo).max()) if p_orig.shape == p_nuevo.shape else float("inf")
        estado = "OK" if dif < 1e-4 else "DIFERENTE"
        ok &= estado == "OK"
        print(f"{estado:9s} {Path(a).name}: {len(p_orig)} ventanas, "
              f"riesgo original={p_orig.mean()*100:.2f} nuevo={p_nuevo.mean()*100:.2f}, "
              f"dif máx por ventana={dif:.2e}")
    return 0 if ok else 1


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    sys.exit(main(sys.argv[1:]))
