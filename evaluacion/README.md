# Evaluación e informe de métricas — en curso

Aquí va el informe reproducible del modelo: un notebook que lee los embeddings
cacheados y el checkpoint, y genera todas las cifras y figuras.

## Insumos (del Drive del equipo, `MyDrive/argo/`)

- `cache/argo_fix.npz`: vectores XLS-R de las 5.542 ventanas del
  entrenamiento 2, con `y`, `speaker`, `generator`, `path` y `split`.
- `../backend/modelo/argo_clf.pt`: el clasificador entregado.
- `zips/habla.rar`: solo para la línea base MFCC, que necesita el audio.

Los `.npz` no se suben al repositorio (`.gitignore`); van en `evaluacion/datos/`.

## Contenido previsto

1. Datos y partición sin fugas: conteos por split, generador y hablante.
2. Por qué EER y no exactitud: la línea base "siempre falso".
3. EER y detección al 1 % y al 5 % de falsas alarmas, con IC95 por bootstrap
   **remuestreando por audio** (no por ventana).
4. Comparación con líneas base: MFCC + regresión logística y W2V2-AASIST si
   alcanza el tiempo.
5. EER por generador (vistos frente a no vistos) y curvas ROC/DET.
6. Por audio: agregación promedio frente a máximo.
7. **Punto de operación**: umbral a 5 % de falsas alarmas calibrado en
   validación. Se escribe en `../backend/modelo/metricas.json` (`umbral.valor`)
   y el backend lo usa sin tocar código.
8. Latencia del backend (`../backend/scripts/benchmark.py`).
9. Límites y riesgos.
