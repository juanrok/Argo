"""API de Argo (FastAPI). Contrato acordado con el frontend: ver docs/API.md.

Ejecutar desde la carpeta backend/:
    uvicorn app.main:app --reload            # modelo real (necesita torch)
    ARGO_SIMULADO=1 uvicorn app.main:app     # detector simulado, sin torch

Documentación interactiva en /docs (Swagger) y esquema en /openapi.json.
"""

from __future__ import annotations

import logging
import mimetypes
import secrets
import shutil
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

from fastapi import Depends, FastAPI, File, Form, Query, Request, Response, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.security import APIKeyHeader
from starlette.exceptions import HTTPException as StarletteHTTPException

from . import servicio
from .audio import (AudioInvalido, AudioMuyCorto, DuracionExcedida,
                    ffmpeg_disponible, formatos_soportados)
from .config import Config, cargar_config
from .db import Repositorio
from .schemas import (Analysis, AnalysisList, AnalysisSummary, ErrorResponse,
                      Health, ModelInfo, NoteUpdate)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("argo.api")


# ---------------------------------------------------------------------------
# Errores con el formato del contrato: {"error": {"code": ..., "message": ...}}
# ---------------------------------------------------------------------------
class ApiError(Exception):
    def __init__(self, status: int, code: str, message: str):
        self.status, self.code, self.message = status, code, message


def _error(status: int, code: str, message: str) -> JSONResponse:
    return JSONResponse(status_code=status,
                        content={"error": {"code": code, "message": message}})


ERRORES = {401: {"model": ErrorResponse}, 404: {"model": ErrorResponse},
           413: {"model": ErrorResponse}, 415: {"model": ErrorResponse},
           422: {"model": ErrorResponse}, 503: {"model": ErrorResponse}}


# ---------------------------------------------------------------------------
def crear_detector(cfg: Config):
    if cfg.simulado:
        from .simulado import DetectorSimulado
        log.warning("MODO SIMULADO: las probabilidades no vienen del modelo")
        return DetectorSimulado()
    from .detector import ArgoDetector   # importa torch solo si hace falta
    return ArgoDetector(cfg.modelo_path, cfg.dispositivo, cfg.lote_ventanas)


@asynccontextmanager
async def lifespan(app: FastAPI):
    cfg = cargar_config()
    app.state.cfg = cfg
    app.state.repo = Repositorio(cfg.data_dir / "argo.db")
    app.state.audios_dir = cfg.data_dir / "audios"
    app.state.audios_dir.mkdir(parents=True, exist_ok=True)
    app.state.detector = None
    app.state.error_modelo = None
    try:
        app.state.detector = crear_detector(cfg)
    except Exception as e:  # la API arranca igual y /health informa el error
        log.exception("No se pudo cargar el modelo")
        app.state.error_modelo = f"{type(e).__name__}: {e}"
    log.info("Umbral=%.3f agregación=%s canal telefónico=%s ffmpeg=%s",
             cfg.umbral, cfg.agregacion, cfg.aplicar_telefono, ffmpeg_disponible())
    yield


app = FastAPI(
    title="Argo API",
    version="1.0.0",
    description="Detector de voz generada por IA para analistas de fraude. "
                "Sube la grabación de una llamada y devuelve un riesgo de 0 a 100, "
                "una etiqueta de acción y los tramos sospechosos.",
    lifespan=lifespan,
)

_cfg_inicial = cargar_config()
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cfg_inicial.cors_origins,
    allow_credentials="*" not in _cfg_inicial.cors_origins,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(ApiError)
async def _manejar_api_error(_: Request, e: ApiError):
    return _error(e.status, e.code, e.message)


@app.exception_handler(StarletteHTTPException)
async def _manejar_http(_: Request, e: StarletteHTTPException):
    mensajes = {404: "Ruta no encontrada.", 405: "Método no permitido."}
    return _error(e.status_code, f"http_{e.status_code}",
                  mensajes.get(e.status_code, str(e.detail)))


@app.exception_handler(RequestValidationError)
async def _manejar_validacion(_: Request, e: RequestValidationError):
    errores = e.errors()
    if any(err.get("loc", [None])[-1] == "file" for err in errores):
        return _error(422, "missing_file", "Falta el archivo de audio (campo 'file').")
    if any(err.get("loc", [None])[-1] == "note" for err in errores):
        return _error(422, "note_too_long", "La nota no puede pasar de 2000 caracteres.")
    return _error(422, "validation_error", "La solicitud no es válida.")


_esquema_api_key = APIKeyHeader(name="X-API-Key", auto_error=False)


def verificar_api_key(
    request: Request,
    x_api_key: str | None = Depends(_esquema_api_key),
    api_key: str | None = Query(default=None, include_in_schema=False),
) -> None:
    """Si ARGO_API_KEY está definida, exige X-API-Key (o ?api_key= para <audio src>)."""
    esperada = request.app.state.cfg.api_key
    if not esperada:
        return
    for candidata in (x_api_key, api_key):
        if candidata and secrets.compare_digest(candidata, esperada):
            return
    raise ApiError(401, "unauthorized", "Acceso no autorizado al servidor de análisis.")


def _detector(request: Request):
    det = request.app.state.detector
    if det is None:
        raise ApiError(503, "model_unavailable",
                       "El modelo no está disponible en este momento. Intenta más tarde.")
    return det


def _version_modelo(cfg: Config) -> str:
    return str(cfg.metricas.get("version_modelo", "desconocida"))


def _a_analysis(d: dict) -> Analysis:
    return Analysis(**{k: v for k, v in d.items() if k != "audio_path"},
                    audio_url=f"/analyses/{d['id']}/audio")


def _obtener_o_404(request: Request, analisis_id: str) -> dict:
    d = request.app.state.repo.obtener(analisis_id)
    if d is None:
        raise ApiError(404, "not_found", "El análisis no existe o fue borrado.")
    return d


# ---------------------------------------------------------------------------
@app.get("/", include_in_schema=False)
def raiz():
    return {"service": "Argo API", "docs": "/docs", "health": "/health"}


@app.get("/health", response_model=Health, tags=["sistema"])
def health(request: Request):
    det = request.app.state.detector
    return Health(
        status="ok" if det else "degraded",
        model_loaded=det is not None,
        mode=det.modo if det else None,
        device=det.dispositivo if det else None,
        error=request.app.state.error_modelo,
    )


@app.get("/model", response_model=ModelInfo, tags=["sistema"],
         dependencies=[Depends(verificar_api_key)], responses=ERRORES)
def model_info(request: Request):
    cfg: Config = request.app.state.cfg
    det = request.app.state.detector
    return ModelInfo(
        version=_version_modelo(cfg),
        mode=det.modo if det else None,
        threshold=cfg.umbral,
        aggregation=cfg.agregacion,
        phone_channel=cfg.aplicar_telefono,
        window_s=det.segundos_ventana if det else 4.0,
        formats=formatos_soportados(),
        max_duration_s=cfg.max_duracion_s,
        max_file_mb=cfg.max_mb,
        metrics=cfg.metricas,
    )


@app.post("/analyses", response_model=Analysis, status_code=201, tags=["análisis"],
          dependencies=[Depends(verificar_api_key)], responses=ERRORES)
def create_analysis(request: Request,
                    file: UploadFile = File(..., description="Grabación wav, mp3 u ogg"),
                    note: str = Form("", max_length=2000)):
    """Analiza una grabación y la guarda. Síncrono: responde con status "done"."""
    cfg: Config = request.app.state.cfg
    det = _detector(request)

    nombre = Path(file.filename or "").name or "audio"
    ext = Path(nombre).suffix.lower()
    formatos = formatos_soportados()
    if ext not in formatos:
        raise ApiError(415, "unsupported_format",
                       f"Formato no soportado. Usa un archivo {', '.join(f[1:] for f in formatos)}.")

    analisis_id = str(uuid.uuid4())
    destino: Path = request.app.state.audios_dir / f"{analisis_id}{ext}"
    try:
        with destino.open("wb") as f:
            shutil.copyfileobj(file.file, f, length=1024 * 1024)
        tamano = destino.stat().st_size
        if tamano == 0:
            raise ApiError(422, "empty_file", "El archivo está vacío.")
        if tamano > cfg.max_mb * 1024 * 1024:
            raise ApiError(413, "file_too_large", f"El archivo pesa más de {cfg.max_mb:g} MB.")
        try:
            res = det.analizar(destino, aplicar_telefono=cfg.aplicar_telefono,
                               max_duracion_s=cfg.max_duracion_s)
        except AudioMuyCorto as e:
            raise ApiError(422, "audio_too_short",
                           "El audio dura menos de 2 segundos. Graba o sube uno más largo.") from e
        except DuracionExcedida as e:
            raise ApiError(413, "audio_too_long",
                           f"El audio dura más de {cfg.max_duracion_s / 60:g} minutos. "
                           "Recórtalo y vuelve a intentarlo.") from e
        except AudioInvalido as e:
            log.info("Audio inválido %s: %s", nombre, e)
            raise ApiError(422, "invalid_audio",
                           "No se pudo leer el audio. Revisa que el archivo no esté dañado.") from e
    except BaseException:
        destino.unlink(missing_ok=True)
        raise

    analisis = {
        "id": analisis_id,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="milliseconds")
                      .replace("+00:00", "Z"),
        "filename": nombre,
        "audio_path": str(destino),
        "note": note,
        "model_version": _version_modelo(cfg),
        "mode": det.modo,
        **servicio.evaluar(res, cfg.umbral, cfg.agregacion),
    }
    request.app.state.repo.crear(analisis)
    log.info("Análisis %s: %s riesgo=%.1f (%d tramos, %.2f s)", analisis_id, nombre,
             analisis["risk_score"], len(analisis["segments"]), analisis["processing_time_s"])
    return _a_analysis(analisis)


@app.get("/analyses", response_model=AnalysisList, tags=["análisis"],
         dependencies=[Depends(verificar_api_key)], responses=ERRORES)
def list_analyses(request: Request,
                  limit: int = Query(50, ge=1, le=200),
                  offset: int = Query(0, ge=0)):
    """Historial, del más reciente al más antiguo (sin los tramos)."""
    total, filas = request.app.state.repo.listar(limit, offset)
    return AnalysisList(total=total, items=[
        AnalysisSummary(**{k: f[k] for k in AnalysisSummary.model_fields}) for f in filas])


@app.get("/analyses/{analysis_id}", response_model=Analysis, tags=["análisis"],
         dependencies=[Depends(verificar_api_key)], responses=ERRORES)
def get_analysis(request: Request, analysis_id: str):
    return _a_analysis(_obtener_o_404(request, analysis_id))


@app.get("/analyses/{analysis_id}/audio", tags=["análisis"],
         dependencies=[Depends(verificar_api_key)], responses=ERRORES)
def get_audio(request: Request, analysis_id: str):
    """Audio original. Acepta ?api_key= para usarlo directo en <audio src> o wavesurfer."""
    d = _obtener_o_404(request, analysis_id)
    ruta = Path(d["audio_path"])
    if not ruta.exists():
        raise ApiError(404, "audio_not_found", "El audio de este análisis ya no existe.")
    tipo = mimetypes.guess_type(d["filename"])[0] or "application/octet-stream"
    return FileResponse(ruta, media_type=tipo, filename=d["filename"])


@app.patch("/analyses/{analysis_id}", response_model=Analysis, tags=["análisis"],
           dependencies=[Depends(verificar_api_key)], responses=ERRORES)
def update_note(request: Request, analysis_id: str, body: NoteUpdate):
    """Edita la nota del analista."""
    if not request.app.state.repo.actualizar_nota(analysis_id, body.note):
        raise ApiError(404, "not_found", "El análisis no existe o fue borrado.")
    return _a_analysis(_obtener_o_404(request, analysis_id))


@app.delete("/analyses/{analysis_id}", status_code=204, tags=["análisis"],
            dependencies=[Depends(verificar_api_key)], responses=ERRORES)
def delete_analysis(request: Request, analysis_id: str):
    """Borra el análisis y su audio (la voz es un dato biométrico sensible)."""
    d = _obtener_o_404(request, analysis_id)
    request.app.state.repo.borrar(analysis_id)
    Path(d["audio_path"]).unlink(missing_ok=True)
    return Response(status_code=204)
