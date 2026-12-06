# Evaluación

Protocolo con el que se miden las cifras del modelo. Parte de los embeddings
cacheados y del checkpoint, sin volver a extraer audio.

## Insumos (del Drive del equipo, `MyDrive/argo/`)

- `cache/argo_fix.npz`: vectores XLS-R de las 5.542 ventanas del
  entrenamiento 2, con `y`, `speaker`, `generator`, `path` y `split`.
- `../backend/modelo/argo_clf.pt`: el clasificador entregado.
- `zips/habla.rar`: audio original, para la línea base MFCC.

Los `.npz` no se suben al repositorio (`.gitignore`); van en `evaluacion/datos/`.

## Protocolo

1. **Partición sin fugas**: por hablante, con los generadores Diff y TTS-VC
   solo en prueba para medir generalización a generadores no vistos.
2. **Métrica principal, EER**: la exactitud engaña con clases desbalanceadas;
   la línea base "siempre falso" lo muestra.
3. **Punto de operación**: detección al 1 % y al 5 % de falsas alarmas.
4. **Intervalos de confianza al 95 %** por bootstrap, remuestreando por audio
   y no por ventana, porque las ventanas de un mismo audio están correlacionadas.
5. **Línea base**: MFCC + regresión logística.
6. **Por generador**: EER de generadores vistos frente a no vistos, con curvas
   ROC y DET.
7. **Por llamada**: agregación promedio frente a máximo de las ventanas.
8. **Umbral**: el que da 5 % de falsas alarmas en validación. Va en
   `../backend/modelo/metricas.json` (`umbral.valor`) y el backend lo usa sin
   tocar código.
9. **Latencia** del backend: `../backend/scripts/benchmark.py`.
