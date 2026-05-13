from __future__ import annotations

import hashlib
import json
import logging
import threading
import uuid
from contextlib import contextmanager
from typing import Iterator

from sqlalchemy import text
from sqlalchemy.engine import Connection
from sqlalchemy.orm import Session

from backend.db import engine

logger = logging.getLogger(__name__)

_LOCK_REGISTRY_GUARD = threading.RLock()
_LOCAL_LOCKS: dict[str, threading.Lock] = {}


def new_ingestion_request_id() -> str:
    return uuid.uuid4().hex[:12]


def _normalized_lock_key(scope: str, resource: str) -> str:
    normalized_scope = str(scope or "lock").strip().lower() or "lock"
    normalized_resource = str(resource or "resource").strip() or "resource"
    digest = hashlib.sha1(f"{normalized_scope}:{normalized_resource}".encode("utf-8")).hexdigest()
    return f"policy:{normalized_scope}:{digest[:40]}"[:64]


def _resolve_connection(session: Session | None) -> tuple[Connection, bool]:
    if session is not None:
        return session.connection(), False
    return engine.connect(), True


def _acquire_local_lock(lock_key: str, timeout_seconds: float) -> threading.Lock:
    with _LOCK_REGISTRY_GUARD:
        lock = _LOCAL_LOCKS.setdefault(lock_key, threading.Lock())
    acquired = lock.acquire(timeout=max(0.0, float(timeout_seconds)))
    if not acquired:
        raise TimeoutError(f"Timed out acquiring local lock {lock_key}")
    return lock


@contextmanager
def named_database_lock(
    *,
    scope: str,
    resource: str,
    timeout_seconds: float = 10.0,
    session: Session | None = None,
) -> Iterator[None]:
    lock_key = _normalized_lock_key(scope, resource)
    connection, owns_connection = _resolve_connection(session)
    local_lock = None

    try:
        dialect_name = str(getattr(connection.dialect, "name", "") or "").lower()
        if dialect_name.startswith("mysql"):
            acquired = connection.execute(
                text("SELECT GET_LOCK(:lock_key, :timeout_seconds)"),
                {
                    "lock_key": lock_key,
                    "timeout_seconds": max(0, int(round(float(timeout_seconds)))),
                },
            ).scalar()
            if int(acquired or 0) != 1:
                raise TimeoutError(f"Timed out acquiring MySQL lock {lock_key}")
        else:
            local_lock = _acquire_local_lock(lock_key, timeout_seconds)
        yield
    finally:
        try:
            if local_lock is not None:
                local_lock.release()
            elif str(getattr(connection.dialect, "name", "") or "").lower().startswith("mysql"):
                connection.execute(
                    text("SELECT RELEASE_LOCK(:lock_key)"),
                    {"lock_key": lock_key},
                )
        except Exception:
            logger.debug("Failed to release ingestion lock %s", lock_key, exc_info=True)
        finally:
            if owns_connection:
                connection.close()


@contextmanager
def multi_resource_lock(
    *,
    scope: str,
    resources,
    timeout_seconds: float = 10.0,
    session: Session | None = None,
) -> Iterator[None]:
    normalized_resources = sorted(
        {
            str(resource or "").strip()
            for resource in (resources or [])
            if str(resource or "").strip()
        }
    )

    if not normalized_resources:
        yield
        return

    with _multi_lock_context(
        scope=scope,
        resources=normalized_resources,
        timeout_seconds=timeout_seconds,
        session=session,
    ):
        yield


@contextmanager
def _multi_lock_context(
    *,
    scope: str,
    resources: list[str],
    timeout_seconds: float,
    session: Session | None,
) -> Iterator[None]:
    lock_contexts = []
    try:
        for resource in resources:
            lock_context = named_database_lock(
                scope=scope,
                resource=resource,
                timeout_seconds=timeout_seconds,
                session=session,
            )
            lock_context.__enter__()
            lock_contexts.append(lock_context)
        yield
    finally:
        while lock_contexts:
            lock_contexts.pop().__exit__(None, None, None)


def log_ingestion_trace(
    *,
    request_id: str,
    operation_type: str,
    filename: str = "",
    document_hash: str = "",
    source: str = "",
    worker_id: str = "",
    document_id: str = "",
    existing_doc_found: bool | None = None,
    insert_attempted: bool | None = None,
    insert_skipped: bool | None = None,
    indexing_started: bool | None = None,
    indexing_completed: bool | None = None,
    retry_triggered: bool | None = None,
    **extra,
) -> None:
    payload = {
        "request_id": str(request_id or ""),
        "worker_id": str(worker_id or threading.current_thread().name),
        "document_id": str(document_id or ""),
        "filename": str(filename or ""),
        "document_hash": str(document_hash or ""),
        "operation_type": str(operation_type or ""),
        "source": str(source or ""),
        "existing_doc_found": existing_doc_found,
        "insert_attempted": insert_attempted,
        "insert_skipped": insert_skipped,
        "indexing_started": indexing_started,
        "indexing_completed": indexing_completed,
        "retry_triggered": retry_triggered,
        **extra,
    }
    logger.info("INGESTION_TRACE | %s", json.dumps(payload, default=str))

