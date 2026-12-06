"""Mide la latencia del detector real (dato para el informe y el pitch).

    python scripts/benchmark.py                   # dispositivo automático
    python scripts/benchmark.py --dispositivo cpu
    python scripts/benchmark.py --audio llamada.wav

Sin --audio usa ruido sintético: la latencia depende de la duración, no del
contenido. Reporta segundos de cómputo por minuto de audio.
"""

from __future__ import annotations

import argparse
import statistics
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import soundfile as sf

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))

from app.detector import ArgoDetector  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dispositivo", default=None)
    ap.add_argument("--audio", default=None)
    ap.add_argument("--duraciones", default="15,30,60,120")
    ap.add_argument("--repeticiones", type=int, default=3)
    ap.add_argument("--lote", type=int, default=8)
    args = ap.parse_args()

    t0 = time.perf_counter()
    det = ArgoDetector(BACKEND / "modelo" / "argo_clf.pt", args.dispositivo, args.lote)
    print(f"Carga del modelo: {time.perf_counter() - t0:.1f} s en {det.dispositivo}")

    with tempfile.TemporaryDirectory() as tmp:
        if args.audio:
            audios = [Path(args.audio)]
        else:
            rng = np.random.default_rng(0)
            audios = []
            for d in (float(x) for x in args.duraciones.split(",")):
                p = Path(tmp) / f"ruido_{d:.0f}s.wav"
                sf.write(p, (0.1 * rng.normal(size=int(d * 16_000))).astype(np.float32), 16_000)
                audios.append(p)

        det.analizar(audios[0])  # calentamiento
        print(f"{'audio':>14s} {'dur (s)':>8s} {'ventanas':>8s} {'proceso (s)':>12s} {'s por min':>10s}")
        for a in audios:
            tiempos, r = [], None
            for _ in range(args.repeticiones):
                r = det.analizar(a)
                tiempos.append(r.tiempo_proceso_s)
            t = statistics.median(tiempos)
            print(f"{a.name:>14s} {r.duracion_s:8.1f} {len(r.probabilidades):8d} "
                  f"{t:12.2f} {t / r.duracion_s * 60:10.2f}")


if __name__ == "__main__":
    main()
