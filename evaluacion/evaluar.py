"""Evaluación del modelo de Argo.

Lee los embeddings del entrenamiento 2 (`datos/argo_fix.npz`) y el clasificador
que usa el backend (`backend/modelo/argo_clf.pt`), y calcula todas las cifras
del informe. Con `--audio` también entrena y evalúa la línea base MFCC +
regresión logística sobre los mismos audios, con el mismo canal telefónico y
las mismas ventanas.

    python evaluacion/evaluar.py --audio C:/datos/argo_habla
    python evaluacion/evaluar.py --audio C:/datos/argo_habla --actualizar-backend

Salidas en `evaluacion/resultados/`: `metricas.json` y `figuras/*.png`.
Con `--actualizar-backend` escribe el umbral calibrado y el resumen en
`backend/modelo/metricas.json`, de donde lo toma el backend.

Convenciones: positivo = voz sintética (1); puntaje alto = más sintético.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

RAIZ = Path(__file__).resolve().parent
REPO = RAIZ.parent
DATOS = RAIZ / "datos"
SALIDA = RAIZ / "resultados"
CKPT = REPO / "backend" / "modelo" / "argo_clf.pt"
METRICAS_BACKEND = REPO / "backend" / "modelo" / "metricas.json"

SEMILLA = 42
VISTOS = ("CycleGAN", "StarGAN", "TTS")
NO_VISTOS = ("Diff", "TTS-VC")
FPR_OBJETIVO = (0.01, 0.05)
SR, W = 16_000, 64_000          # 16 kHz, ventanas de 4 s


# ---------------------------------------------------------------------------
# Métricas
# ---------------------------------------------------------------------------
def curva(y: np.ndarray, s: np.ndarray):
    """FPR y TPR en cada umbral distinto (empates agrupados), desde (0, 0)."""
    o = np.argsort(-s, kind="mergesort")
    l, ss = y[o], s[o]
    P, N = max(int((y == 1).sum()), 1), max(int((y == 0).sum()), 1)
    tpr, fpr = np.cumsum(l == 1) / P, np.cumsum(l == 0) / N
    corte = np.r_[ss[1:] != ss[:-1], True]
    return np.r_[0.0, fpr[corte]], np.r_[0.0, tpr[corte]]


def eer(y, s) -> float:
    """Tasa de error igual: punto donde FPR = FNR (misma fórmula del notebook)."""
    fpr, tpr = curva(y, s)
    fnr = 1 - tpr
    i = int(np.argmin(np.abs(fpr - fnr)))
    return float((fpr[i] + fnr[i]) / 2)


def det_a(y, s, fpr_obj: float) -> float:
    """Proporción de voces sintéticas detectadas si solo se permite marcar
    como sospechoso a `fpr_obj` de las voces reales."""
    fpr, tpr = curva(y, s)
    ok = fpr <= fpr_obj + 1e-12
    return float(tpr[ok].max()) if ok.any() else 0.0


def metricas(y, s) -> np.ndarray:
    return np.array([eer(y, s)] + [det_a(y, s, f) for f in FPR_OBJETIVO])


def bootstrap(fn, y, s, unidad, n, rng) -> np.ndarray:
    """IC95 percentil. Remuestrea UNIDADES (audios u hablantes) con reemplazo,
    estratificado por clase: las ventanas de un mismo audio no son
    independientes, así que no se remuestrean sueltas."""
    grupos = {}
    for c in (0, 1):
        m = y == c
        _, inv = np.unique(unidad[m], return_inverse=True)
        base = np.flatnonzero(m)
        orden = np.argsort(inv, kind="mergesort")
        cortes = np.flatnonzero(np.diff(inv[orden])) + 1
        grupos[c] = np.split(base[orden], cortes)
    vals = []
    for _ in range(n):
        partes = []
        for c in (0, 1):
            g = grupos[c]
            partes += [g[i] for i in rng.integers(0, len(g), len(g))]
        idx = np.concatenate(partes)
        vals.append(fn(y[idx], s[idx]))
    vals = np.asarray(vals)
    return np.percentile(vals, [2.5, 97.5], axis=0)


def resumen(y, s, unidad, rng, n_boot) -> dict:
    m = metricas(y, s)
    lo, hi = bootstrap(metricas, y, s, unidad, n_boot, rng)
    r = {"n_reales": int((y == 0).sum()), "n_sinteticos": int((y == 1).sum()),
         "eer": round(float(m[0]), 4), "eer_ic95": [round(float(lo[0]), 4), round(float(hi[0]), 4)]}
    for k, f in enumerate(FPR_OBJETIVO, start=1):
        clave = f"deteccion_fpr{int(f * 100)}"
        r[clave] = round(float(m[k]), 4)
        r[clave + "_ic95"] = [round(float(lo[k]), 4), round(float(hi[k]), 4)]
    return r


# ---------------------------------------------------------------------------
# Datos
# ---------------------------------------------------------------------------
def cargar() -> dict:
    with np.load(DATOS / "argo_fix.npz", allow_pickle=False) as d:
        return {k: d[k] for k in d.files}


def puntajes_argo(X: np.ndarray) -> np.ndarray:
    ck = torch.load(CKPT, map_location="cpu", weights_only=True)
    a = ck["arch"]
    net = nn.Sequential(nn.Linear(a["in_dim"], a["hidden"]), nn.ReLU(),
                        nn.Dropout(a["dropout"]), nn.Linear(a["hidden"], 1))
    net.load_state_dict(ck["state_dict"])
    net.eval()
    with torch.no_grad():
        return torch.sigmoid(net(torch.from_numpy(X).float()).squeeze(-1)).numpy().astype(np.float64)


def por_audio(d: dict, s: np.ndarray, modo: str) -> dict:
    """Agrega las ventanas de cada audio (promedio o máximo), como el backend."""
    rutas, primero, inv = np.unique(d["path"], return_index=True, return_inverse=True)
    n = np.bincount(inv)
    if modo == "mean":
        agg = np.bincount(inv, weights=s) / n
    else:
        agg = np.full(len(rutas), -np.inf)
        np.maximum.at(agg, inv, s)
    return {"s": agg, "y": d["y"][primero], "generator": d["generator"][primero],
            "split": d["split"][primero], "speaker": d["speaker"][primero],
            "path": rutas, "n_ventanas": n}


def subconjuntos(gen: np.ndarray, y: np.ndarray) -> dict:
    """Reales de la partición frente a cada generador o grupo de generadores."""
    out = {"todos": np.ones(len(y), bool),
           "vistos": (y == 0) | np.isin(gen, VISTOS),
           "no_vistos": (y == 0) | np.isin(gen, NO_VISTOS)}
    for g in VISTOS + NO_VISTOS:
        out[g] = (y == 0) | (gen == g)
    return out


def evaluar_bloque(y, s, gen, unidad, split, rng, n_boot) -> dict:
    out = {}
    for nombre, m in subconjuntos(gen, y).items():
        m = m & (split == "test")
        if len(np.unique(y[m])) == 2:
            out[nombre] = resumen(y[m], s[m], unidad[m], rng, n_boot)
    return out


def umbral_a_fpr(s_reales: np.ndarray, f: float) -> float:
    """Umbral más bajo con FPR <= f (se marca si p >= umbral, como el backend)."""
    r = np.sort(s_reales)[::-1]
    k = int(np.floor(f * len(r)))
    if k == 0:
        return float(r[0] + 1e-6)
    t = (r[k] + r[k - 1]) / 2
    for dec in (4, 5, 6):
        tr = round(float(t), dec)
        if r[k] < tr <= r[k - 1]:
            return tr
    return float(t)


def tasas(y, s, thr) -> np.ndarray:
    alerta = s >= thr
    return np.array([alerta[y == 0].mean(), alerta[y == 1].mean(), (alerta == (y == 1)).mean()])


def punto_operacion(fa: dict, thr: float, rng, n_boot) -> dict:
    m = fa["split"] == "test"
    y, s, g, u = fa["y"][m], fa["s"][m], fa["generator"][m], fa["path"][m]
    t = tasas(y, s, thr)
    lo, hi = bootstrap(lambda yy, ss: tasas(yy, ss, thr), y, s, u, n_boot, rng)
    r = {"umbral": thr,
         "falsas_alarmas": round(float(t[0]), 4), "falsas_alarmas_ic95": [round(float(lo[0]), 4), round(float(hi[0]), 4)],
         "deteccion": round(float(t[1]), 4), "deteccion_ic95": [round(float(lo[1]), 4), round(float(hi[1]), 4)],
         "exactitud": round(float(t[2]), 4),
         "deteccion_por_generador": {}}
    for gen in VISTOS + NO_VISTOS:
        mm = g == gen
        r["deteccion_por_generador"][gen] = round(float((s[mm] >= thr).mean()), 4)
    return r


# ---------------------------------------------------------------------------
# Partición: cruces de identidad
# ---------------------------------------------------------------------------
ID = re.compile(r"[a-z]{3}_\d{5}")


def cruces_identidad(fa: dict, s_test_reales: np.ndarray | None = None) -> dict:
    """La partición del notebook separa por hablante de ORIGEN. Aquí se mide
    cuántos audios de prueba involucran a una persona que también aparece en
    entrenamiento (como origen, como voz imitada o como voz de TTS)."""
    ids = [set(ID.findall(Path(p).name)) for p in fa["path"]]
    tr_todos, tr_reales = set(), set()
    for k, sp in enumerate(fa["split"]):
        if sp == "train":
            tr_todos |= ids[k]
            if fa["y"][k] == 0:
                tr_reales |= ids[k]
    out = {}
    for gen in ("Real",) + VISTOS + NO_VISTOS:
        idx = [k for k in range(len(ids)) if fa["split"][k] == "test" and fa["generator"][k] == gen]
        if not idx:
            continue
        out[gen] = {"audios": len(idx),
                    "con_persona_en_train": round(sum(bool(ids[k] & tr_todos) for k in idx) / len(idx), 3),
                    "con_voz_real_en_train": round(sum(bool(ids[k] & tr_reales) for k in idx) / len(idx), 3)}
    # Sensibilidad: ¿las voces reales de prueba cuya identidad aparece en
    # entrenamiento (imitada por un generador) dan más falsas alarmas?
    m = (fa["split"] == "test") & (fa["y"] == 0)
    idx = np.flatnonzero(m)
    cruza = np.array([bool(ids[k] & tr_todos) for k in idx])
    s = fa["s"][idx]
    out["reales_prueba_puntaje_medio"] = {
        "identidad_imitada_en_train": round(float(s[cruza].mean()), 4),
        "identidad_no_vista": round(float(s[~cruza].mean()), 4),
        "n": [int(cruza.sum()), int((~cruza).sum())]}
    return out


# ---------------------------------------------------------------------------
# Línea base MFCC + regresión logística
# ---------------------------------------------------------------------------
def _telefono(w: torch.Tensor) -> torch.Tensor:
    import torchaudio
    import torchaudio.functional as AF
    x = w.unsqueeze(0)
    x = AF.highpass_biquad(x, SR, 300)
    x = AF.lowpass_biquad(x, SR, 3400)
    x = AF.resample(x, SR, 8000).clamp(-1, 1)
    x = torchaudio.transforms.MuLawDecoding(256)(torchaudio.transforms.MuLawEncoding(256)(x))
    return AF.resample(x, 8000, SR).squeeze(0)


def _ventanas(w: torch.Tensor) -> list[torch.Tensor]:
    o = []
    for i in range(0, max(1, len(w)), W):
        c = w[i:i + W]
        if len(c) < W:
            if len(c) < W // 2:
                break
            c = torch.nn.functional.pad(c, (0, W - len(c)))
        o.append(c)
    return o


def mfcc_por_ventana(d: dict, dir_audio: Path) -> np.ndarray:
    """20 MFCC por ventana (media y desviación en el tiempo = 40 valores), en
    el mismo orden de ventanas que el .npz. Se cachea en datos/mfcc_ventanas.npz."""
    cache = DATOS / "mfcc_ventanas.npz"
    if cache.exists():
        with np.load(cache, allow_pickle=False) as c:
            if len(c["F"]) == len(d["path"]):
                return c["F"]
    import soundfile as sf
    import torchaudio
    import torchaudio.functional as AF
    mfcc = torchaudio.transforms.MFCC(sample_rate=SR, n_mfcc=20,
                                      melkwargs={"n_fft": 400, "hop_length": 160, "n_mels": 40})
    rutas, inv = np.unique(d["path"], return_inverse=True)
    esperadas = np.bincount(inv)
    F = np.zeros((len(d["path"]), 40), np.float32)
    distintas = 0
    t0 = time.time()
    for k, ruta in enumerate(rutas):
        a, sr = sf.read(str(dir_audio / ruta), dtype="float32", always_2d=True)
        w = torch.from_numpy(a.mean(axis=1))
        if sr != SR:
            w = AF.resample(w, sr, SR)
        vs = _ventanas(_telefono(w))
        if len(vs) != esperadas[k]:
            distintas += 1
        f = mfcc(torch.stack(vs[:esperadas[k]]))                   # [v, 20, T]
        feats = torch.cat([f.mean(-1), f.std(-1)], dim=1).numpy()  # [v, 40]
        F[np.flatnonzero(inv == k)] = feats
        if (k + 1) % 500 == 0:
            print(f"  MFCC {k + 1}/{len(rutas)} ({time.time() - t0:.0f} s)", flush=True)
    if distintas:
        print(f"  AVISO: {distintas} audios con un número de ventanas distinto al del .npz")
    np.savez_compressed(cache, F=F)
    return F


def linea_base_mfcc(d: dict, F: np.ndarray) -> tuple[np.ndarray, dict]:
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    tr, va = d["split"] == "train", d["split"] == "val"
    mejor = None
    for C in (0.01, 0.1, 1.0, 10.0):          # C se elige en validación
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000, class_weight="balanced"))
        clf.fit(F[tr], d["y"][tr])
        e = eer(d["y"][va], clf.predict_proba(F[va])[:, 1])
        if mejor is None or e < mejor[0]:
            mejor = (e, C, clf)
    return mejor[2].predict_proba(F)[:, 1], {"C": mejor[1], "eer_val_ventana": round(mejor[0], 4)}


# ---------------------------------------------------------------------------
# Figuras
# ---------------------------------------------------------------------------
AZUL, NARANJA = "#257de0", "#f47230"
TEXTO, TEXTO2, REJILLA = "#191919", "#666666", "#e5e5e5"


def _coma(v: float, dec: int = 1) -> str:
    return f"{v:.{dec}f}".replace(".", ",")


def _ejes_coma(ax):
    from matplotlib.ticker import FuncFormatter
    f = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ","))
    ax.xaxis.set_major_formatter(f)
    ax.yaxis.set_major_formatter(f)


def _estilo(ax):
    for lado in ("top", "right"):
        ax.spines[lado].set_visible(False)
    for lado in ("left", "bottom"):
        ax.spines[lado].set_color(REJILLA)
    ax.tick_params(colors=TEXTO2, labelsize=10)
    ax.xaxis.label.set_color(TEXTO2)
    ax.yaxis.label.set_color(TEXTO2)


def figuras(res: dict, fa_argo: dict, fa_mfcc: dict | None, thr: float, carpeta: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    carpeta.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "figure.dpi": 150})

    # 1) EER por generador, con IC95
    gens = list(VISTOS + NO_VISTOS)
    bloque = res["argo"]["por_audio"]
    vals = [bloque[g]["eer"] * 100 for g in gens]
    lo = [bloque[g]["eer_ic95"][0] * 100 for g in gens]
    hi = [bloque[g]["eer_ic95"][1] * 100 for g in gens]
    col = [AZUL if g in VISTOS else NARANJA for g in gens]
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    ypos = np.arange(len(gens))[::-1]
    ax.barh(ypos, vals, height=0.5, color=col, zorder=2)
    ax.errorbar(vals, ypos, xerr=[np.subtract(vals, lo), np.subtract(hi, vals)], fmt="none",
                ecolor=TEXTO2, elinewidth=1.2, capsize=3, zorder=3)
    for yp, v, h in zip(ypos, vals, hi):
        ax.text(h + 0.4, yp, f"{_coma(v)} %", va="center", fontsize=10, color=TEXTO)
    ax.set_yticks(ypos, gens)
    ax.set_xlabel("EER por audio (%) · menor es mejor · líneas = IC95")
    ax.set_xlim(0, max(hi) * 1.25)
    ax.grid(axis="x", color=REJILLA, zorder=0)
    _estilo(ax)
    _ejes_coma(ax)
    ax.legend(handles=[Line2D([], [], color=AZUL, lw=6, label="visto en entrenamiento"),
                       Line2D([], [], color=NARANJA, lw=6, label="no visto")],
              frameon=False, loc="lower right", fontsize=9, labelcolor=TEXTO)
    ax.set_title("Argo: EER en prueba por generador", loc="left", fontsize=12, color=TEXTO)
    fig.tight_layout()
    fig.savefig(carpeta / "eer_por_generador.png")
    plt.close(fig)

    # 2) Curva ROC (zona de pocas falsas alarmas), Argo frente a MFCC
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    series = [("Argo (XLS-R + MLP)", fa_argo, AZUL)]
    if fa_mfcc is not None:
        series.append(("Línea base MFCC + reg. logística", fa_mfcc, NARANJA))
    for nombre, fa, c in series:
        m = fa["split"] == "test"
        fpr, tpr = curva(fa["y"][m], fa["s"][m])
        ax.plot(fpr * 100, tpr * 100, color=c, lw=2, label=nombre, drawstyle="steps-post")
    for f in FPR_OBJETIVO:
        ax.axvline(f * 100, color=TEXTO2, lw=0.8, ls=(0, (3, 3)))
        ax.text(f * 100 + 0.3, 62, f"{int(f * 100)} %", color=TEXTO2, fontsize=9)
    ax.set_xlim(0, 30)
    ax.set_ylim(0, 101)
    ax.set_xlabel("Voces reales marcadas como sospechosas (%)")
    ax.set_ylabel("Voces sintéticas detectadas (%)")
    ax.grid(color=REJILLA)
    _estilo(ax)
    _ejes_coma(ax)
    ax.legend(frameon=False, loc="lower right", fontsize=9, labelcolor=TEXTO)
    ax.set_title("Curva ROC en prueba, por audio", loc="left", fontsize=12, color=TEXTO)
    fig.tight_layout()
    fig.savefig(carpeta / "roc_prueba.png")
    plt.close(fig)

    # 3) Distribución de puntajes en prueba con el umbral del backend
    m = fa_argo["split"] == "test"
    y, s = fa_argo["y"][m], fa_argo["s"][m]
    fig, ax = plt.subplots(figsize=(7.0, 3.6))
    bins = np.linspace(0, 1, 26)
    for clase, c, nombre in ((0, AZUL, "voz real"), (1, NARANJA, "voz sintética")):
        v = s[y == clase]
        ax.hist(v, bins=bins, color=c, alpha=0.25, histtype="stepfilled")
        ax.hist(v, bins=bins, color=c, lw=2, histtype="step", label=f"{nombre} (n={len(v)})")
    ax.axvline(thr, color=TEXTO, lw=1.2)
    ax.text(thr - 0.015, ax.get_ylim()[1] * 0.55, f"umbral\n{_coma(thr, 2)}", fontsize=9,
            color=TEXTO, ha="right")
    ax.set_xlabel("Probabilidad de voz sintética (promedio de los tramos del audio)")
    ax.set_ylabel("Audios")
    ax.grid(axis="y", color=REJILLA)
    ax.set_axisbelow(True)
    _estilo(ax)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.55, 1.0), fontsize=9, labelcolor=TEXTO)
    ax.set_title("Puntajes de Argo en prueba", loc="left", fontsize=12, color=TEXTO)
    _ejes_coma(ax)
    fig.tight_layout()
    fig.savefig(carpeta / "puntajes_prueba.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--audio", type=Path, help="carpeta con FinalDataset_16khz/ (para la línea base MFCC)")
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--actualizar-backend", action="store_true")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    rng = np.random.default_rng(SEMILLA)

    d = cargar()
    s = puntajes_argo(d["X"])
    y, split, gen, path, spk = d["y"], d["split"], d["generator"], d["path"], d["speaker"]

    # 0) Reproducción de las cifras del notebook (por ventana)
    rep = {sp: round(eer(y[split == sp], s[split == sp]), 4) for sp in ("val", "test")}
    print(f"Reproducción (por ventana): EER val {rep['val']:.2%}, prueba {rep['test']:.2%} "
          f"(notebook: 9,11 % y 12,13 %)")

    # 1) Elección de la agregación por audio, EN VALIDACIÓN
    fa = {modo: por_audio(d, s, modo) for modo in ("mean", "max")}
    eer_val = {modo: round(eer(f["y"][f["split"] == "val"], f["s"][f["split"] == "val"]), 4) for modo, f in fa.items()}
    agregacion = min(eer_val, key=eer_val.get)
    print(f"EER de validación por audio: promedio {eer_val['mean']:.2%}, máximo {eer_val['max']:.2%} "
          f"-> se usa '{agregacion}'")
    fa_argo = fa[agregacion]

    # 2) Umbral calibrado en validación
    reales_val = fa_argo["s"][(fa_argo["split"] == "val") & (fa_argo["y"] == 0)]
    umbrales = {f"fpr{int(f * 100)}": umbral_a_fpr(reales_val, f) for f in FPR_OBJETIVO}
    thr = umbrales["fpr5"]

    res = {
        "version_modelo": "argo-mlp-2026-11-30",
        "datos": {
            "fuente": "entrenamiento/argo_colab.ipynb, celdas 38-39 (cache argo_fix.npz)",
            "dataset": "HABLA (Latin-American Voice Anti-spoofing Dataset, Universidad de los Andes)",
            "canal_telefonico": True,
            "particion": "por hablante de origen; Diff y TTS-VC solo en prueba",
            "ventanas": {sp: int((split == sp).sum()) for sp in ("train", "val", "test")},
            "audios": {sp: int((fa_argo["split"] == sp).sum()) for sp in ("train", "val", "test")},
            "hablantes": {sp: int(len(set(spk[split == sp]))) for sp in ("train", "val", "test")},
        },
        "reproduccion_notebook_eer_ventana": rep,
        "agregacion": {"elegida": agregacion, "eer_val_por_audio": eer_val},
        "argo": {
            "por_ventana": evaluar_bloque(y, s, gen, path, split, rng, args.bootstrap),
            "por_audio": evaluar_bloque(fa_argo["y"], fa_argo["s"], fa_argo["generator"], fa_argo["path"],
                                        fa_argo["split"], rng, args.bootstrap),
            "por_audio_otra_agregacion": evaluar_bloque(
                fa["max" if agregacion == "mean" else "mean"]["y"], fa["max" if agregacion == "mean" else "mean"]["s"],
                fa_argo["generator"], fa_argo["path"], fa_argo["split"], rng, args.bootstrap)["todos"],
            "por_audio_bootstrap_por_hablante": resumen(
                fa_argo["y"][fa_argo["split"] == "test"], fa_argo["s"][fa_argo["split"] == "test"],
                fa_argo["speaker"][fa_argo["split"] == "test"], rng, args.bootstrap),
            "por_ventana_bootstrap_por_ventana": resumen(
                y[split == "test"], s[split == "test"], np.arange(len(y))[split == "test"].astype(str), rng, args.bootstrap),
        },
        "umbral": {"valor": thr, "agregacion": agregacion,
                   "criterio": "5 % de falsas alarmas en validación, por audio",
                   "umbral_fpr1_validacion": umbrales["fpr1"]},
        "punto_operacion_prueba": {"fpr5": punto_operacion(fa_argo, thr, rng, args.bootstrap),
                                   "fpr1": punto_operacion(fa_argo, umbrales["fpr1"], rng, args.bootstrap)},
        "lineas_base": {},
        "particion_cruces_identidad": cruces_identidad(fa_argo),
    }

    # Siempre "falso": la exactitud engaña
    m = fa_argo["split"] == "test"
    res["lineas_base"]["siempre_falso"] = {
        "exactitud_por_audio": round(float((fa_argo["y"][m] == 1).mean()), 4),
        "exactitud_por_ventana": round(float((y[split == "test"] == 1).mean()), 4),
        "eer": 0.5, "deteccion_fpr1": 0.0, "deteccion_fpr5": 0.0}

    fa_mfcc = None
    if args.audio:
        print("Línea base MFCC: extrayendo características ...")
        F = mfcc_por_ventana(d, args.audio)
        s_m, info = linea_base_mfcc(d, F)
        fa_mfcc = por_audio(d, s_m, agregacion)
        res["lineas_base"]["mfcc_logreg"] = {
            **info, "caracteristicas": "20 MFCC por ventana de 4 s (media y desviación), con canal telefónico",
            "por_ventana": evaluar_bloque(y, s_m, gen, path, split, rng, args.bootstrap)["todos"],
            "por_audio": evaluar_bloque(fa_mfcc["y"], fa_mfcc["s"], fa_mfcc["generator"], fa_mfcc["path"],
                                        fa_mfcc["split"], rng, args.bootstrap)}

    SALIDA.mkdir(exist_ok=True)
    (SALIDA / "metricas.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    figuras(res, fa_argo, fa_mfcc, thr, SALIDA / "figuras")
    print(f"Escrito {SALIDA / 'metricas.json'} y figuras en {SALIDA / 'figuras'}")

    # Resumen en consola
    def fila(nombre, r):
        return (f"  {nombre:28s} EER {r['eer']:6.2%} [{r['eer_ic95'][0]:.2%}-{r['eer_ic95'][1]:.2%}]  "
                f"det@1% {r['deteccion_fpr1']:6.2%}  det@5% {r['deteccion_fpr5']:6.2%}")
    print("\nArgo, prueba, por audio:")
    for k, r in res["argo"]["por_audio"].items():
        print(fila(k, r))
    if fa_mfcc is not None:
        print("Línea base MFCC, prueba, por audio:")
        for k, r in res["lineas_base"]["mfcc_logreg"]["por_audio"].items():
            print(fila(k, r))
    po = res["punto_operacion_prueba"]["fpr5"]
    print(f"\nUmbral (5 % FA en val): {thr}  ->  en prueba: falsas alarmas {po['falsas_alarmas']:.1%}, "
          f"detección {po['deteccion']:.1%}, por generador {po['deteccion_por_generador']}")

    if args.actualizar_backend:
        actualizar_backend(res)


def actualizar_backend(res: dict):
    a = res["argo"]["por_audio"]
    out = {
        "version_modelo": res["version_modelo"],
        "nota": "Cifras de evaluacion/evaluar.py sobre el entrenamiento 2. Detalle en evaluacion/resultados/metricas.json.",
        "datos": res["datos"],
        "nivel": "audio (agregación de los tramos de 4 s)",
        "umbral": res["umbral"],
        "prueba": {
            "eer": a["todos"]["eer"], "eer_ic95": a["todos"]["eer_ic95"],
            "deteccion_fpr1": a["todos"]["deteccion_fpr1"], "deteccion_fpr5": a["todos"]["deteccion_fpr5"],
            "eer_vistos": a["vistos"]["eer"], "eer_no_vistos": a["no_vistos"]["eer"],
            "eer_por_generador": {g: a[g]["eer"] for g in VISTOS + NO_VISTOS},
            "generadores_no_vistos": list(NO_VISTOS),
            "punto_operacion": {k: res["punto_operacion_prueba"]["fpr5"][k]
                                for k in ("falsas_alarmas", "deteccion", "deteccion_por_generador")},
        },
    }
    METRICAS_BACKEND.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Actualizado {METRICAS_BACKEND}")


if __name__ == "__main__":
    main()
