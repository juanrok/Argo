"""Detector real: wav2vec 2.0 XLS-R congelado + MLP de 2 capas.

Reproduce el preprocesamiento de entrenamiento (entrenamiento/argo_colab.ipynb,
celda 38) y de entrenamiento/entrega_original/infer.py:

    mono -> 16 kHz -> canal telefónico (300-3400 Hz, 8 kHz, mu-law) -> 16 kHz
    -> ventanas de 4 s (la última se rellena si dura >= 2 s)
    -> XLS-R (mean-pool temporal, 1024) -> MLP -> sigmoide = P(sintético)

Cambios frente a infer.py, sin alterar el resultado:
  - procesa las ventanas en lotes (infer.py mandaba todas juntas y una llamada
    larga agotaba la memoria);
  - lee el audio con soundfile/ffmpeg (torchaudio.load ya no decodifica solo
    desde torchaudio 2.9);
  - en GPU usa fp16 en el extractor, igual que al calcular los embeddings de
    entrenamiento.
"""

from __future__ import annotations

import logging
import threading
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torchaudio
import torchaudio.functional as AF
from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2Model

from .audio import (AudioMuyCorto, ResultadoAnalisis, decodificar,
                    validar_duracion)

log = logging.getLogger("argo.detector")


def construir_clasificador(in_dim: int = 1024, hidden: int = 256,
                           dropout: float = 0.3) -> nn.Sequential:
    """Misma arquitectura que entrega_original/model.py."""
    return nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(),
                         nn.Dropout(dropout), nn.Linear(hidden, 1))


class ArgoDetector:
    modo = "real"

    def __init__(self, ckpt_path: str | Path, dispositivo: str | None = None,
                 lote_ventanas: int = 8):
        self.dispositivo = dispositivo or ("cuda" if torch.cuda.is_available() else "cpu")
        self.lote = max(1, lote_ventanas)
        self._lock = threading.Lock()   # una inferencia a la vez: el modelo pesa ~1,2 GB

        t0 = time.perf_counter()
        ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
        arq = ck["arch"]
        self.clf = construir_clasificador(arq["in_dim"], arq["hidden"], arq["dropout"])
        self.clf.load_state_dict(ck["state_dict"])
        self.clf.to(self.dispositivo).eval()

        self.extractor_nombre = ck["extractor"]
        self.feat = Wav2Vec2FeatureExtractor.from_pretrained(self.extractor_nombre)
        self.xlsr = Wav2Vec2Model.from_pretrained(self.extractor_nombre)
        self.xlsr.to(self.dispositivo).eval()
        for p in self.xlsr.parameters():
            p.requires_grad_(False)

        self.sr = int(ck["sample_rate"])
        self.segundos_ventana = float(ck["window_seconds"])
        self.W = int(self.segundos_ventana * self.sr)
        log.info("Modelo cargado en %s (%.1f s)", self.dispositivo, time.perf_counter() - t0)

    def info(self) -> dict:
        return {"modo": self.modo, "dispositivo": self.dispositivo,
                "extractor": self.extractor_nombre}

    # ---- preprocesamiento (idéntico al entrenamiento) ---------------------
    def _telefono(self, w: torch.Tensor) -> torch.Tensor:
        x = w.unsqueeze(0)
        x = AF.highpass_biquad(x, self.sr, 300)
        x = AF.lowpass_biquad(x, self.sr, 3400)
        x = AF.resample(x, self.sr, 8000).clamp(-1, 1)
        x = torchaudio.transforms.MuLawDecoding(256)(torchaudio.transforms.MuLawEncoding(256)(x))
        return AF.resample(x, 8000, self.sr).squeeze(0)

    def _ventanas(self, w: torch.Tensor) -> list[torch.Tensor]:
        o = []
        for i in range(0, max(1, len(w)), self.W):
            c = w[i:i + self.W]
            if len(c) < self.W:
                if len(c) < self.W // 2:
                    break
                c = torch.nn.functional.pad(c, (0, self.W - len(c)))
            o.append(c)
        return o

    @torch.no_grad()
    def _probabilidades(self, ventanas: list[torch.Tensor]) -> np.ndarray:
        usar_fp16 = self.dispositivo.startswith("cuda")
        salida = []
        for i in range(0, len(ventanas), self.lote):
            lote = ventanas[i:i + self.lote]
            inp = self.feat([x.numpy() for x in lote], sampling_rate=self.sr,
                            return_tensors="pt", padding=True).input_values.to(self.dispositivo)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=usar_fp16):
                h = self.xlsr(inp).last_hidden_state
            h = h.float().mean(1)
            salida.append(torch.sigmoid(self.clf(h).squeeze(-1)).cpu().numpy())
        return np.concatenate(salida)

    def analizar(self, path: str | Path, aplicar_telefono: bool = True,
                 max_duracion_s: float | None = None) -> ResultadoAnalisis:
        onda, sr = decodificar(path)
        duracion = validar_duracion(len(onda), sr, max_duracion_s)

        t0 = time.perf_counter()
        w = torch.from_numpy(onda)
        if sr != self.sr:
            w = AF.resample(w, sr, self.sr)
        if aplicar_telefono:
            w = self._telefono(w)
        ventanas = self._ventanas(w)
        if not ventanas:
            raise AudioMuyCorto(
                f"El audio dura {duracion:.1f} s; se necesitan al menos "
                f"{self.segundos_ventana / 2:.0f} s")
        with self._lock:
            probs = self._probabilidades(ventanas)
        return ResultadoAnalisis(
            duracion_s=duracion,
            probabilidades=[float(p) for p in probs],
            segundos_ventana=self.segundos_ventana,
            tiempo_proceso_s=time.perf_counter() - t0,
        )
