import json
import logging
import os
from contextvars import ContextVar
from logging.handlers import RotatingFileHandler
from pathlib import Path

from . import config

logger = logging.getLogger("backend.core.rag")
DEBUG_LOGGING_ENABLED = str(os.getenv("RAG_DEBUG_LOGS", "false")).strip().lower() in {"1", "true", "yes"}
_LOG_CONTEXT: ContextVar[dict[str, object]] = ContextVar("rag_log_context", default={})
_HIGH_SIGNAL_INFO_EVENTS = {
    "ANSWER_FINAL",
    "CIRCUIT_BREAKER",
    "FINAL_SELECTED_DOCS",
    "QDRANT_EXHAUSTED",
    "QDRANT_RETRY",
    "QUERY_START",
    "QUERY_TIMINGS",
    "QUEUE_WORKER_PAUSED",
    "VECTOR_SEARCH_RESULTS",
}
_NOISY_INFO_EVENTS = {
    "BM25_RETRIEVAL_DEBUG",
    "CANDIDATES_AFTER_RANKING",
    "CANDIDATES_BEFORE_RANKING",
    "CHUNKS_SELECTED",
    "DOCUMENTS_RETRIEVED",
    "FILTERED_RESULTS_COUNT",
    "FINAL_CONTEXT",
    "FINAL_CONTEXT_SENT",
    "FINAL_CONTEXT_SENT_TO_LLM",
    "FINAL_CHUNKS",
    "HYBRID_RETRIEVAL_FUSION",
    "PIPELINE_CHECKPOINT",
    "PIPELINE_STAGE",
    "POST_RETRIEVAL_RERANKING",
    "RERANKER_CACHE",
    "RERANKING_STAGE",
    "RETRIEVAL_HEALTH",
    "RETRIEVAL_PIPELINE_STAGE",
    "RETRIEVAL_REFINEMENT",
    "RETRIEVAL_SCORE_GATE",
    "RETRIEVAL_SEARCH_PATH",
    "RETRIEVAL_SLOW",
    "RETRIEVAL_TIME",
    "RETRIEVAL_TIME_MS",
    "RETRIEVAL_TIMINGS",
    "SIMILARITY_SCORES",
    "TIER_FILTER_APPLIED",
    "TIER_SEARCH_RESULT",
    "VECTOR_DB_CALLED",
    "VECTOR_SEARCH_STARTED",
    "EMBEDDING_STARTED",
    "QDRANT_QUERY_TIME",
    "QUERY_MODE",
    "query_received",
    "retrieval skipped unexpectedly",
    "final_prompt_sent_to_llm",
    "llm_raw_output",
    "retrieved_chunks_preview",
    "retrieved_doc_ids",
    "streamed_chunks_sequence",
}


class _WindowsSafeRotatingFileHandler(RotatingFileHandler):
    """
    RotatingFileHandler subclass that tolerates Windows file-lock errors
    (WinError 32) during log rotation.

    On Windows, the log file can be locked by another handler or process
    for a brief moment, causing os.rename() to throw PermissionError.
    Instead of crashing the entire logging framework, we swallow the
    rotation error and keep writing to the existing log file.
    """

    def doRollover(self):
        try:
            super().doRollover()
        except PermissionError:
            # Windows file lock — skip rotation this cycle, keep logging
            pass
        except OSError as exc:
            # Catch any other OS-level rename/delete failures gracefully
            if getattr(exc, "winerror", None) in {32, 33}:  # sharing/lock errors
                pass
            else:
                raise

    def rotate(self, source, dest):
        """Override rotate to handle Windows locks on the backup files."""
        try:
            if os.path.exists(dest):
                os.remove(dest)
            os.rename(source, dest)
        except PermissionError:
            pass  # Skip this rotation — another process has the file
        except OSError as exc:
            if getattr(exc, "winerror", None) in {32, 33}:
                pass
            else:
                raise


def get_log_context() -> dict[str, object]:
    active_context = _LOG_CONTEXT.get()
    if not isinstance(active_context, dict):
        return {}
    return dict(active_context)


def push_log_context(**payload):
    normalized_payload = {
        str(key): value
        for key, value in dict(payload or {}).items()
        if value not in (None, "", ())
    }
    active_context = get_log_context()
    active_context.update(normalized_payload)
    return _LOG_CONTEXT.set(active_context)


def pop_log_context(token) -> None:
    _LOG_CONTEXT.reset(token)


def configure_rag_logging():
    root_logger = logging.getLogger()

    if not root_logger.handlers:
        logging.basicConfig(level=logging.INFO)

    for noisy_logger_name in ("httpx", "httpcore", "qdrant_client", "qdrant_client.http", "urllib3"):
        logging.getLogger(noisy_logger_name).setLevel(logging.WARNING)

    if any(
        isinstance(handler, RotatingFileHandler)
        and Path(getattr(handler, "baseFilename", "")).name == config.RAG_LOG_PATH.name
        for handler in root_logger.handlers
    ):
        return

    file_handler = _WindowsSafeRotatingFileHandler(
        config.RAG_LOG_PATH,
        maxBytes=2 * 1024 * 1024,
        backupCount=3,
        encoding="utf-8",
        delay=True,   # Don't open the file until the first log write
    )
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s")
    )
    root_logger.addHandler(file_handler)



def log_event(event: str, **payload):
    normalized_event = str(event or "").strip()
    enriched_payload = {**get_log_context(), **payload}
    if DEBUG_LOGGING_ENABLED:
        logger.info("%s | %s", normalized_event, json.dumps(enriched_payload, default=str))
        return
    upper_event = normalized_event.upper()
    if normalized_event in _HIGH_SIGNAL_INFO_EVENTS or any(
        token in upper_event for token in ("ERROR", "FAILED", "EXHAUSTED", "TIMEOUT")
    ):
        logger.info("%s | %s", normalized_event, json.dumps(enriched_payload, default=str))
        return
    if normalized_event in _NOISY_INFO_EVENTS:
        logger.debug("%s | %s", normalized_event, json.dumps(enriched_payload, default=str))
        return
    if "RETRY" in upper_event or "CACHE" in upper_event or "PIPELINE" in upper_event:
        logger.debug("%s | %s", normalized_event, json.dumps(enriched_payload, default=str))
        return
    if normalized_event.startswith("QDRANT_") and normalized_event not in _HIGH_SIGNAL_INFO_EVENTS:
        logger.debug("%s | %s", normalized_event, json.dumps(enriched_payload, default=str))
        return
    logger.debug("%s | %s", normalized_event, json.dumps(enriched_payload, default=str))


def log_pipeline_trace(stage: str, *, input_count: int, output_count: int, **payload):
    drop_point = bool(int(input_count) > 0 and int(output_count) == 0)
    enriched_payload = {**get_log_context(), **payload}
    if DEBUG_LOGGING_ENABLED:
        log_event(
            "PIPELINE_STAGE",
            stage=str(stage),
            input_count=int(input_count),
            output_count=int(output_count),
            drop_point=drop_point,
            **enriched_payload,
        )
    logger.debug(
        "PIPELINE_TRACE | %s",
        json.dumps(
            {
                "stage": str(stage),
                "input_count": int(input_count),
                "output_count": int(output_count),
                "drop_point": drop_point,
                **enriched_payload,
            },
            default=str,
        ),
    )
    return drop_point
