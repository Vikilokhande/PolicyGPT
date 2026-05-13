import logging
import threading

from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from backend.core import configure_rag_logging, warm_runtime_dependencies
from backend.core.query_activity import acquire_query_activity
from backend.pdf_utils import HIGHLIGHTS_DIR
from backend.services.voice_transcription import load_whisper

from .routes.analytics import router as analytics_router
from .routes.auth import router as auth_router
from .routes.chat_history import router as chat_history_router
from .routes.debug import router as debug_router
from .routes.documents import router as documents_router
from .routes.evaluate import router as evaluate_router
from .routes.health import router as health_router
from .routes.hr_requests import router as hr_requests_router
from .routes.query import router as query_router
from .routes.system import router as system_router
from .routes.upload import router as upload_router
from .routes.voice_query import router as voice_query_router
from .routes.voice_ws import router as voice_ws_router

load_dotenv()
logger = logging.getLogger(__name__)

configure_rag_logging()

app = FastAPI(title="DockTalk")
_TRACKED_QUERY_PATHS = frozenset({"/ask", "/sources", "/evaluate"})
_STARTUP_THREAD_LOCK = threading.Lock()
_STARTUP_THREAD_STARTED = False


def _should_track_query_activity(request: Request) -> bool:
    normalized_path = str(request.url.path or "").rstrip("/") or "/"
    return normalized_path in _TRACKED_QUERY_PATHS


def _warm_dependencies_in_background():
    try:
        warm_runtime_dependencies()
    except Exception as warmup_exc:
        logger.warning("Runtime dependency warmup failed at startup: %s", warmup_exc)

    try:
        load_whisper()
    except Exception as whisper_exc:
        logger.warning("Whisper warmup failed at startup: %s", whisper_exc)

    try:
        from backend.rag.reranking import get_candidate_reranker

        get_candidate_reranker()._load_model()
    except Exception as reranker_exc:
        logger.warning("Cross-encoder warmup failed at startup: %s", reranker_exc)


@app.middleware("http")
async def query_activity_middleware(request: Request, call_next):
    if not _should_track_query_activity(request):
        return await call_next(request)

    activity_token = acquire_query_activity()
    try:
        response = await call_next(request)
    except Exception:
        activity_token.release()
        raise

    body_iterator = getattr(response, "body_iterator", None)
    if body_iterator is None:
        activity_token.release()
        return response

    async def _tracked_body():
        try:
            async for chunk in body_iterator:
                yield chunk
        finally:
            activity_token.release()

    response.body_iterator = _tracked_body()
    return response


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["*"],
)


@app.on_event("startup")
def init_models():
    global _STARTUP_THREAD_STARTED

    with _STARTUP_THREAD_LOCK:
        if _STARTUP_THREAD_STARTED:
            return

        # Keep startup non-blocking so the API can bind even if optional warmups
        # are delayed by external services such as Qdrant.
        thread = threading.Thread(
            target=_warm_dependencies_in_background,
            daemon=True,
            name="startup-warmup",
        )
        thread.start()
        _STARTUP_THREAD_STARTED = True


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.error(
        "Internal server error handling %s %s: %s",
        request.method,
        request.url.path,
        str(exc),
        exc_info=exc,
    )
    return JSONResponse(status_code=500, content={"error": "Internal Server Error"})


app.include_router(auth_router)
app.include_router(health_router)
app.include_router(system_router)
app.include_router(query_router)
app.include_router(evaluate_router)
app.include_router(chat_history_router)
app.include_router(documents_router)
app.include_router(analytics_router)
app.include_router(upload_router)
app.include_router(voice_query_router)
app.include_router(voice_ws_router)
app.include_router(hr_requests_router)
app.include_router(debug_router)
app.mount("/highlights", StaticFiles(directory=str(HIGHLIGHTS_DIR)), name="highlights")
