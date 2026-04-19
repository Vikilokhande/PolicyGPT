import json
import logging
import os
from logging.handlers import RotatingFileHandler
from pathlib import Path

from . import config

logger = logging.getLogger("backend.core.rag")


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
    logger.info("%s | %s", event, json.dumps(payload, default=str))


def log_pipeline_trace(stage: str, *, input_count: int, output_count: int, **payload):
    drop_point = bool(int(input_count) > 0 and int(output_count) == 0)
    log_event(
        "PIPELINE_STAGE",
        stage=str(stage),
        input_count=int(input_count),
        output_count=int(output_count),
        drop_point=drop_point,
        **payload,
    )
    log_event(
        "PIPELINE_TRACE",
        stage=str(stage),
        input_count=int(input_count),
        output_count=int(output_count),
        drop_point=drop_point,
        **payload,
    )
    return drop_point
