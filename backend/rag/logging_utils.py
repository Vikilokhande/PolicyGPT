import json
import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path

from . import config

logger = logging.getLogger("backend.core.rag")


def configure_rag_logging():
    root_logger = logging.getLogger()

    if not root_logger.handlers:
        logging.basicConfig(level=logging.INFO)

    if any(
        isinstance(handler, RotatingFileHandler)
        and Path(getattr(handler, "baseFilename", "")).name == config.RAG_LOG_PATH.name
        for handler in root_logger.handlers
    ):
        return

    file_handler = RotatingFileHandler(
        config.RAG_LOG_PATH,
        maxBytes=2 * 1024 * 1024,
        backupCount=3,
        encoding="utf-8",
    )
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s")
    )
    root_logger.addHandler(file_handler)


def log_event(event: str, **payload):
    logger.info("%s | %s", event, json.dumps(payload, default=str))
