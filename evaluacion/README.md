# Evaluación

- [`INFORME.md`](INFORME.md): el informe de métricas, con resultados, figuras y límites.
- [`evaluar.py`](evaluar.py): calcula todas las cifras del informe.
- [`resultados/`](resultados/): `metricas.json` con todas las cifras y `figuras/`
  en PNG.

## Insumos (del Drive del equipo, `MyDrive/argo/`)

- `cache/argo_fix.npz`: vectores XLS-R de las 5.542 ventanas del
  entrenamiento 2, con `y`, `speaker`, `generator`, `path` y `split`.
- `zips/habla.rar`: audio original, solo para la línea base MFCC. Basta con
  extraer los 4.182 audios que lista el `.npz`.
- El clasificador es el del backend: `../backend/modelo/argo_clf.pt`.

Los datos van en `evaluacion/datos/` y no se suben al repositorio
(`.gitignore`).

## Correr

```bash
pip install -r evaluacion/requirements.txt
python evaluacion/evaluar.py --audio <carpeta con FinalDataset_16khz/>
python evaluacion/evaluar.py --audio <carpeta> --actualizar-backend   # escribe el umbral en backend/modelo/metricas.json
```

Sin `--audio`, calcula todo menos la línea base MFCC. Las características MFCC
se guardan en `datos/mfcc_ventanas.npz` para no recalcularlas.
