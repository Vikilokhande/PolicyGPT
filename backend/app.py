import logging

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from backend.core import configure_rag_logging
from backend.db import Base, engine, ensure_policy_documents_schema
from backend.pdf_utils import HIGHLIGHTS_DIR
from backend.services.document_runtime_cache import refresh_document_runtime_cache

from .routes.analytics import router as analytics_router
from .routes.auth import router as auth_router
from .routes.chat_history import router as chat_history_router
from .routes.documents import router as documents_router
from .routes.query import router as query_router
from .routes.system import router as system_router
from .routes.upload import router as upload_router

load_dotenv()
logger = logging.getLogger(__name__)

configure_rag_logging()
ensure_policy_documents_schema()
Base.metadata.create_all(bind=engine)
refresh_document_runtime_cache()

app = FastAPI(title="PolicyGPT")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(auth_router)
app.include_router(system_router)
app.include_router(query_router)
app.include_router(chat_history_router)
app.include_router(documents_router)
app.include_router(analytics_router)
app.include_router(upload_router)
app.mount("/highlights", StaticFiles(directory=str(HIGHLIGHTS_DIR)), name="highlights")
