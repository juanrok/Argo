# Argo - detector de voz sintetica (clasificador)

Modelo: wav2vec 2.0 XLS-R (congelado, se descarga de HuggingFace) + MLP entrenado.
Entrena/evalua sobre HABLA (espanol LATAM). Solo se incluye el MLP (`argo_clf.pt`);
el extractor XLS-R lo baja `transformers` automaticamente.

## Instalar
    pip install -r requirements.txt

## Usar
    from infer import ArgoDetector
    det = ArgoDetector("argo_clf.pt")
    det.predict("llamada.wav")
    # -> {"riesgo": 0-100, "etiqueta": ..., "segmentos_sospechosos": [...]}

Entrada: ruta a un audio (wav/mp3/ogg). Salida: riesgo 0-100 (prob. de voz
sintetica), etiqueta de accion y segmentos sospechosos de 4s.
`apply_phone=True` aplica el canal telefonico (recomendado para audio de call center).

## Notas
- Salida sigmoide: 1 = sintetico, 0 = real. Umbral por defecto 0.5, ajustable.
- El modelo carga el extractor una vez al instanciar `ArgoDetector` (hazlo una sola vez).
- Metricas (porcion de test): EER global ~12%; generadores vistos 3-7%;
  generador no visto tipo difusion ~21% (limite de generalizacion conocido).
