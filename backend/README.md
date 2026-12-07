# Argo · backend

API en FastAPI que carga el modelo una sola vez, recibe la grabación, la
analiza y guarda cada análisis como un caso (SQLite y el audio en disco). El
contrato con el front está en [`../docs/API.md`](../docs/API.md).

```
app/
  main.py        rutas, errores {"error": {code, message}}, CORS, API key
  detector.py    modelo real: XLS-R congelado + MLP (mismo preprocesamiento que el Colab)
  simulado.py    detector falso, sin torch, para desarrollar el front
  audio.py       lectura de audio (soundfile; ffmpeg de respaldo) y reglas de ventaneo
  servicio.py    de probabilidades por tramo a risk_score, label y segments
  db.py          persistencia SQLite
  schemas.py     modelos de respuesta (lo que valida el zod del front)
  config.py      variables ARGO_* (ver .env.example)
modelo/
  argo_clf.pt    pesos del MLP (el extractor XLS-R se descarga de Hugging Face)
  metricas.json  métricas y umbral; el backend toma de aquí umbral.valor
scripts/
  verificar_paridad.py  compara contra entrenamiento/entrega_original/infer.py
  benchmark.py          latencia por minuto de audio
tests/           pytest, en modo simulado
```

## Correr en local

Python 3.12. El primer arranque con el modelo real descarga el extractor
`facebook/wav2vec2-xls-r-300m` (~1,2 GB) a la caché de Hugging Face.

```bash
cd backend
python -m venv .venv
# Windows: .venv\Scripts\activate   |   Mac/Linux: source .venv/bin/activate

# Con GPU NVIDIA (opcional, antes del resto):
pip install torch==2.11.0 torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/cu128

pip install -r requirements.txt
uvicorn app.main:app --reload            # http://localhost:8000/docs
```

Para usar un archivo de configuración: `cp .env.example .env` y arrancar con
`uvicorn app.main:app --env-file .env`.

### Modo simulado (sin torch)

Sirve para trabajar en el front sin instalar el modelo. Las respuestas tienen
la misma forma, pero los números son falsos (`"mode": "simulated"`).

```bash
pip install -r requirements-base.txt
ARGO_SIMULADO=1 uvicorn app.main:app --reload      # PowerShell: $env:ARGO_SIMULADO="1"; uvicorn ...
```

## Pruebas

```bash
pip install -r requirements-dev.txt
pytest                                   # 25 pruebas, modo simulado, ~5 s
python scripts/verificar_paridad.py audio.wav   # mismo resultado que infer.py original
python scripts/benchmark.py              # latencia
```

`tests/test_api.py::cumple_zod` replica el `AnalysisSchema` del front. Si
alguien cambia un campo, la prueba falla aquí antes de romper la interfaz.

## Verificado

- **Paridad con la entrega original**: misma probabilidad por tramo que
  `entrega_original/infer.py` (diferencia máxima de 5e-07).
- **Contrato**: la respuesta real del modelo pasa el zod de `frontend/lib/api.ts`.
- **Prueba rápida**: una voz sintética de Windows (Sabina, es-MX), un generador
  que el modelo no vio, da `risk_score` 93,3 y `escalate`.
- **Latencia** (RTX 4060 Ti; CPU de escritorio):

  | Dispositivo | Segundos de cómputo por minuto de audio | Llamada de 2 min |
  |---|---|---|
  | GPU (CUDA, fp16) | 0,17 | 0,3 s |
  | CPU | 7,5 | 15 s |

## Configuración

Ver [`.env.example`](.env.example). Lo más importante:

| Variable | Por defecto | Para qué |
|---|---|---|
| `ARGO_UMBRAL` | `umbral.valor` de `modelo/metricas.json` (0,3479, calibrado en `evaluacion/`) | Umbral de decisión |
| `ARGO_AGREGACION` | `mean` | `mean` o `max` para el riesgo de la llamada |
| `ARGO_CORS_ORIGINS` | `http://localhost:3000` | URL del front |
| `ARGO_API_KEY` | vacío (abierto) | Clave opcional (`X-API-Key`) |
| `ARGO_SIMULADO` | `0` | `1` = detector falso, sin torch |
| `ARGO_MAX_DURACION_S` / `ARGO_MAX_MB` | 180 / 25 | Límites de carga |

## Despliegue para la demo (este PC + Cloudflare Tunnel)

El backend corre en el PC con la RTX 4060 Ti y se publica con un túnel rápido
de Cloudflare (gratis, sin cuenta). Hugging Face Spaces dejó de ser gratis para
Spaces con Docker, y los planes gratuitos de Render, Railway o Koyeb dan
512 MB de RAM o menos, y el modelo necesita unos 3 GB.

```powershell
winget install --id Cloudflare.cloudflared      # una sola vez
.\backend\scripts\demo_local.ps1 -Front "https://<url-del-front>.vercel.app"
```

El script arranca el modelo, espera a `/health`, abre el túnel e imprime la
URL `https://….trycloudflare.com`. Esa URL va en `NEXT_PUBLIC_API_URL` del
front. Cambia cada vez que se reinicia el túnel, así que el día de la demo
conviene arrancarlo temprano y no cerrarlo. Plan B sin internet:
`-SinTunel`, con el front en `localhost:3000`.

## Docker

```bash
docker build -t argo-backend backend/
docker run -p 8000:8000 -v argo-data:/app/data argo-backend
```

La imagen es para CPU e incluye ffmpeg (que añade m4a, webm y opus) y el
extractor ya descargado, así que arranca sin conexión. Corre con el usuario
1000 y el puerto en `$PORT`, que es lo que pide Hugging Face Spaces.

## Decisiones

- **Síncrono**: el análisis tarda segundos, así que se responde directamente
  con `status: "done"`. El front ya soporta ambos casos.
- **Canal telefónico siempre activo**: el modelo se entrenó con audio
  degradado a 8 kHz y mu-law. Sin ese canal, la entrada no se parecería a lo
  que vio en entrenamiento.
- **Lotes de 8 tramos**: `infer.py` mandaba todos los tramos juntos, y una
  llamada larga agotaba la memoria.
- **Un análisis a la vez** (lock): el modelo ocupa ~1,2 GB; las peticiones
  concurrentes esperan su turno.
- **Umbral fuera del código**: vive en `modelo/metricas.json` (o en
  `ARGO_UMBRAL`), así que el punto de operación se cambia sin tocar código.
