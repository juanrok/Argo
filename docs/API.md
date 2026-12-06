# Contrato de la API de Argo

Contrato entre `frontend/` y `backend/`. Parte del que propuso el front
(`frontend/lib/api.ts` y `frontend/README.md`) y le suma rutas para el
historial, las notas y el borrado, que pide la propuesta.

La referencia viva está en `/docs` (Swagger) y `/openapi.json` del backend en
ejecución.

- **URL base**: `NEXT_PUBLIC_API_URL`; en local, `http://localhost:8000`.
- **Fechas**: ISO 8601 UTC, por ejemplo `2026-12-07T15:04:05.123Z`.
- **Escalas**: `risk_score` va de 0 a 100; `threshold` y `p_synthetic` van de 0 a 1.

## Rutas

| Método | Ruta | Para qué | Estado en el front |
|---|---|---|---|
| POST | `/analyses` | Sube una grabación y la analiza | ✅ ya lo usa |
| GET | `/analyses/{id}` | Detalle de un análisis | ✅ (polling; no hace falta porque la respuesta es síncrona) |
| GET | `/analyses?limit=50&offset=0` | Historial, del más reciente al más antiguo | ➕ nuevo |
| PATCH | `/analyses/{id}` | Cambia la nota del analista | ➕ nuevo |
| DELETE | `/analyses/{id}` | Borra el análisis y su audio | ➕ nuevo |
| GET | `/analyses/{id}/audio` | Audio original (para la forma de onda en el historial) | ➕ nuevo |
| GET | `/model` | Versión, umbral, formatos, límites y métricas | ➕ nuevo (opcional) |
| GET | `/health` | Estado del servicio (sin clave) | ➕ nuevo (opcional) |

### `POST /analyses`

`multipart/form-data`:

| Campo | Obligatorio | Nota |
|---|---|---|
| `file` | sí | wav, mp3, ogg o flac, hasta 25 MB y 3 minutos |
| `note` | no | nota del analista, hasta 2000 caracteres |

La respuesta es **síncrona**: llega con `status: "done"` y código `201`, así
que el front no necesita consultar de nuevo. El análisis tarda unos 0,2 s por
minuto de audio en GPU y unos 7,5 s por minuto en CPU.

```json
{
  "id": "3679732d-2e72-43d1-9745-5878e5362163",
  "created_at": "2026-12-06T17:38:57.989Z",
  "filename": "sintetico_sabina.wav",
  "status": "done",
  "duration_s": 21.01,
  "risk_score": 93.3,
  "label": "escalate",
  "aggregation": "mean",
  "threshold": 0.5,
  "model_version": "argo-mlp-2026-11-30",
  "segments": [
    {"start_s": 0.0,  "end_s": 4.0,  "p_synthetic": 0.9636, "suspicious": true},
    {"start_s": 4.0,  "end_s": 8.0,  "p_synthetic": 0.9408, "suspicious": true},
    {"start_s": 8.0,  "end_s": 12.0, "p_synthetic": 0.8082, "suspicious": true},
    {"start_s": 12.0, "end_s": 16.0, "p_synthetic": 0.9916, "suspicious": true},
    {"start_s": 16.0, "end_s": 20.0, "p_synthetic": 0.9601, "suspicious": true}
  ],
  "note": "",
  "error": null,
  "mode": "real",
  "processing_time_s": 0.363,
  "audio_url": "/analyses/3679732d-2e72-43d1-9745-5878e5362163/audio",
  "notice": "Argo solo recomienda escalar a una verificación adicional; no debe usarse para negar un servicio por sí solo."
}
```

Esta es una respuesta real del modelo sobre una voz sintética de Windows
(Sabina, es-MX). La validamos contra el `AnalysisSchema` de zod del front.

Reglas:

- **`label`**: `escalate` si la probabilidad agregada es mayor o igual a
  `threshold`; si no, `human`.
- **`risk_score`**: es `mean` (promedio) o `max` (peor tramo) de
  `p_synthetic`, multiplicado por 100.
- **`segments`**: tramos de 4 s sin solapamiento. El último se descarta si
  dura menos de 2 s; si se conserva, `end_s` es la duración del audio. Un tramo
  es `suspicious` si `p_synthetic >= threshold`.
- **Campos extra**: `mode`, `processing_time_s`, `audio_url` y `notice` no
  están en el zod del front. Zod los ignora, así que no rompen nada.
  - `mode: "simulated"` significa que el backend corre sin modelo y los
    números son falsos.
  - `audio_url` es relativa: hay que anteponer la URL base.

### `GET /analyses`

```json
{
  "total": 37,
  "items": [
    {"id": "…", "created_at": "…", "filename": "llamada.wav", "status": "done",
     "duration_s": 21.0, "risk_score": 71.4, "label": "escalate", "note": "…"}
  ]
}
```

El resumen no trae `segments`. Para el detalle se usa `GET /analyses/{id}`.

### `PATCH /analyses/{id}`

Cuerpo JSON `{"note": "Se hizo devolución de llamada; cliente confirmó."}`.
Devuelve el análisis completo actualizado.

### `DELETE /analyses/{id}`

Responde `204` sin cuerpo. Borra también el audio: la voz es un dato
biométrico sensible.

### `GET /model`

```json
{
  "version": "argo-mlp-2026-11-30", "mode": "real", "threshold": 0.5,
  "aggregation": "mean", "phone_channel": true, "window_s": 4.0,
  "formats": [".flac", ".mp3", ".ogg", ".wav"], "max_duration_s": 180.0,
  "max_file_mb": 25.0, "metrics": {"…": "backend/modelo/metricas.json"}, "notice": "…"
}
```

### `GET /health`

```json
{"status": "ok", "model_loaded": true, "mode": "real", "device": "cuda", "error": null}
```

## Errores

Todos siguen el formato del front:
`{"error": {"code": "...", "message": "..."}}`. El `message` está en español
y se puede mostrar tal cual.

| HTTP | `code` | Cuándo |
|---|---|---|
| 401 | `unauthorized` | Falta la API key o es incorrecta (solo si el backend tiene `ARGO_API_KEY`) |
| 404 | `not_found`, `audio_not_found`, `http_404` | No existe el análisis, su audio o la ruta |
| 413 | `file_too_large` | Pesa más de 25 MB |
| 413 | `audio_too_long` | Dura más de 3 minutos |
| 415 | `unsupported_format` | Extensión no soportada |
| 422 | `audio_too_short` | Dura menos de 2 s (mismo código que usa el mock del front) |
| 422 | `invalid_audio`, `empty_file` | No es un audio legible o está vacío |
| 422 | `missing_file`, `note_too_long`, `validation_error` | Solicitud mal formada |
| 503 | `model_unavailable` | El modelo no cargó (ver `/health`) |

## Autenticación (opcional)

Si el backend define `ARGO_API_KEY`, todas las rutas excepto `/health` exigen
el encabezado `X-API-Key`. Para `<audio src>` o wavesurfer, que no envían
encabezados, se acepta `?api_key=`.

Una clave en `NEXT_PUBLIC_*` queda visible en el navegador, así que solo frena
el uso casual. Para la demo basta. Para algo serio, el front debería llamar
al backend desde una ruta de servidor de Next.js que agregue la clave.

## CORS

Por defecto el backend acepta `http://localhost:3000`. Si el front se
despliega en otra URL (Vercel, por ejemplo), hay que agregarla a
`ARGO_CORS_ORIGINS`, separando las URL con comas.
