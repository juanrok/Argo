"""Pruebas de la lógica de decisión (sin API)."""

from app.audio import ResultadoAnalisis, contar_ventanas
from app.servicio import agregar, evaluar


def res(probs, duracion):
    return ResultadoAnalisis(duracion_s=duracion, probabilidades=probs,
                             segundos_ventana=4.0, tiempo_proceso_s=0.1)


def test_agregacion():
    assert agregar([0.2, 0.4, 0.9], "mean") == 0.5
    assert agregar([0.2, 0.4, 0.9], "max") == 0.9


def test_umbral_inclusivo_como_el_front():
    # el contrato dice "suspicious si p_synthetic alcanza el umbral" (>=)
    r = evaluar(res([0.5, 0.49], 8.0), 0.5, "max")
    assert r["label"] == "escalate"
    assert [s["suspicious"] for s in r["segments"]] == [True, False]


def test_un_tramo_sintetico_mean_vs_max():
    r = res([0.1, 0.1, 0.95, 0.1], 16.0)
    assert evaluar(r, 0.5, "mean")["label"] == "human"     # el promedio lo diluye
    assert evaluar(r, 0.5, "max")["label"] == "escalate"


def test_ultimo_tramo_termina_en_la_duracion():
    segs = evaluar(res([0.9, 0.8, 0.1, 0.7, 0.6], 18.5), 0.5, "mean")["segments"]
    assert [(s["start_s"], s["end_s"]) for s in segs][-1] == (16.0, 18.5)


def test_conteo_de_ventanas_como_en_entrenamiento():
    W = 64_000
    assert contar_ventanas(W - 1, W) == 1          # 3,99 s
    assert contar_ventanas(W // 2 - 1, W) == 0     # < 2 s: nada
    assert contar_ventanas(W // 2, W) == 1         # 2 s exactos: se rellena
    assert contar_ventanas(2 * W, W) == 2
    assert contar_ventanas(2 * W + W // 2 - 1, W) == 2
