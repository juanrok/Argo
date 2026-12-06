# Entrenamiento

- `argo_colab.ipynb`: notebook de Colab (GPU T4) con todo el flujo. Incluye
  descarga de HABLA, partición sin fugas, embeddings XLS-R cacheados,
  entrenamiento del MLP y evaluación.
- `entrega_original/`: el paquete exportado por el notebook (celda 40) tal como
  se entregó (`infer.py`, `model.py`, `README.md`). Los pesos
  (`argo_clf.pt`) viven en `../backend/modelo/`. El único cambio es
  `requirements.txt`, que venía con `\n` literales en una sola línea.

## Qué hay en el notebook

| Celdas | Qué hacen | Estado |
|---|---|---|
| 9–19 | Módulos `config`, `audio_pipeline`, `embeddings`, `data_index`, `model`, `dataset`, `metrics`, `baselines`, `train`, `evaluate` | código base |
| 21–24 | Descarga de HABLA (Zenodo, .rar de 7,5 GB) y extracción | OK. UMNG no se descargó |
| 26–32 | **Entrenamiento 1** sobre HABLA completo: EER de test 3,60 % | **No válido**: los ~16.000 audios de la carpeta `Diff` quedaron etiquetados como voz real (38.816 "reales" frente a los 22.984 que tiene `Real/`) |
| 33–37 | Diagnóstico del error de etiquetas | — |
| 38–39 | **Entrenamiento 2 (el modelo entregado)**: submuestra de 4.200 audios, partición por hablante, Diff y TTS-VC solo en test, canal telefónico. Val EER 9,11 %; test EER 12,13 % (CycleGAN 3,05 %, StarGAN 5,78 %, TTS 6,63 %, **Diff 20,69 %**, TTS-VC 2,00 %) | válido; métricas por ventana de 4 s |
| 40–41 | Exportación del paquete y prueba rápida | OK |

Los artefactos (embeddings `cache/argo_fix.npz`, checkpoints, `habla.rar`)
están en el Drive del equipo: `MyDrive/argo/`.

## Pendientes conocidos

- Las líneas base (MFCC + regresión logística, W2V2-AASIST) no se corrieron.
- Los conjuntos UMNG y propio no se evaluaron.
- Las cifras del entrenamiento 2 no tienen intervalos de confianza ni
  detección al 1 % y al 5 % de falsas alarmas. Ambas cosas las cubre
  `../evaluacion/`.
