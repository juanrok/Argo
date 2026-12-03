# Argo · frontend

Pantalla para grabar o subir una llamada y ver el puntaje de riesgo, la etiqueta y los tramos sospechosos sobre la forma de onda.

## Correrlo

```bash
cd frontend
npm install
npm run dev        # http://localhost:3000
npm test           # pruebas unitarias
```

Sin configurar nada usa un **mock**: los resultados son de prueba y la pantalla lo dice. Para conectarlo al backend:

```bash
NEXT_PUBLIC_API_URL=http://localhost:8000 npm run dev
```

## Contrato con el backend

- `POST /analyses` con `multipart/form-data`, campo `file` (wav, mp3 u ogg, hasta 25 MB). Responde el caso con `status` `pending`, `processing` o `done`.
- `GET /analyses/{id}`: el frontend consulta cada 2 s hasta que `status` sea `done` o `error`. Si el backend responde `done` de una vez, no consulta.
- Errores: código HTTP no 2xx con `{"error": {"code": "...", "message": "..."}}`. El `message` se muestra tal cual al usuario.

El caso completo (el esquema exacto está en `lib/api.ts`):

```json
{
  "id": "c_0423",
  "created_at": "2026-12-02T18:30:00Z",
  "filename": "llamada_0423.wav",
  "status": "done",
  "duration_s": 10.4,
  "risk_score": 61.4,
  "label": "escalate",
  "aggregation": "mean",
  "threshold": 0.5,
  "model_version": "argo-xlsr300m-mlp-v0",
  "segments": [
    {"start_s": 0.0, "end_s": 4.0, "p_synthetic": 0.12, "suspicious": false},
    {"start_s": 4.0, "end_s": 8.0, "p_synthetic": 0.91, "suspicious": true},
    {"start_s": 8.0, "end_s": 10.4, "p_synthetic": 0.81, "suspicious": true}
  ],
  "note": "",
  "error": null
}
```

- `label`: `human` o `escalate`.
- `risk_score`: 0 a 100, promedio (`mean`) o máximo (`max`) de `p_synthetic` × 100.
- `threshold`: umbral de probabilidad; un tramo es `suspicious` si `p_synthetic` lo alcanza.
- `segments`: tramos de 4 s sin solapamiento; la última ventana se descarta si dura menos de 2 s (igual que en el Colab).

La grabación del micrófono se convierte en el navegador a wav mono de 16 kHz antes de enviarla.
