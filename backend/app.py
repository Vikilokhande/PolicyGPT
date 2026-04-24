import logging

from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from backend.core import configure_rag_logging
from backend.db import Base, engine, ensure_policy_documents_schema
from backend.pdf_utils import HIGHLIGHTS_DIR
from backend.services.document_runtime_cache import refresh_document_runtime_cache

from .routes.analytics import router as analytics_router
from .routes.auth import router as auth_router
from .routes.chat_history import router as chat_history_router
from .routes.documents import router as documents_router
from .routes.evaluate import router as evaluate_router
from .routes.health import router as health_router
from .routes.query import router as query_router
from .routes.system import router as system_router
from .routes.upload import router as upload_router
from .routes.voice_ws import router as voice_ws_router

load_dotenv()
logger = logging.getLogger(__name__)

configure_rag_logging()
try:
    ensure_policy_documents_schema()
except Exception as _schema_exc:
    logger.warning(
        "Could not run DB schema migration at startup (MySQL may be unavailable): %s — "
        "the app will continue; schema will be applied on next successful connection.",
        _schema_exc,
    )
try:
    Base.metadata.create_all(bind=engine)
except Exception as _ddl_exc:
    logger.warning("Base.metadata.create_all failed: %s", _ddl_exc)
try:
    refresh_document_runtime_cache()
except Exception as _cache_exc:
    logger.warning("refresh_document_runtime_cache failed at startup (MySQL may be down): %s", _cache_exc)


app = FastAPI(title="PolicyGPT")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],

)

@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.error(f"Internal server error handling {request.method} {request.url.path}: {str(exc)}", exc_info=exc)
    return JSONResponse(
        status_code=500,
        content={"error": "Internal Server Error"}
    )

app.include_router(auth_router)
app.include_router(health_router)
app.include_router(system_router)
app.include_router(query_router)
app.include_router(evaluate_router)
app.include_router(chat_history_router)
app.include_router(documents_router)
app.include_router(analytics_router)
app.include_router(upload_router)
app.include_router(voice_ws_router)
app.mount("/highlights", StaticFiles(directory=str(HIGHLIGHTS_DIR)), name="highlights")

# Start the durable indexing queue worker
try:
    from backend.core.indexing_queue import start_queue_worker
    start_queue_worker()
except Exception as _queue_exc:
    logger.warning("Could not start indexing queue worker: %s", _queue_exc)
