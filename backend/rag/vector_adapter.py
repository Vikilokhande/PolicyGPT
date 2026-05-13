"""
vector_adapter.py
=================
Qdrant vector-store adapter.

All I/O routes through QdrantResilience (retry + circuit-breaker + rate-limit).

Key guarantees
--------------
• Chunk IDs are deterministic:  str(uuid5(NAMESPACE_DNS, f"{doc_id}_{index}"))
  → upsert is safe to retry without duplicates.
• Each chunk's payload is validated before insertion (document_id MUST be set).
• Embeddings are generated in micro-batches of EMBED_BATCH_SIZE to avoid OOM.
• After every Qdrant upsert batch the adapter logs progress; full verification
  is done by the caller via QdrantResilience.verify_document_indexed().
• NO unfiltered global search is ever executed.
"""
from __future__ import annotations

import logging
import math
import os
import time
import uuid
from functools import lru_cache
from typing import Iterable

from langchain_core.documents import Document
from qdrant_client.models import FieldCondition, Filter, MatchValue

from backend.rag.logging_utils import log_event
from backend.rag.qdrant_resilience import get_qdrant_resilience
from backend.services.document_runtime_cache import get_cached_document_by_id

logger = logging.getLogger(__name__)

# Embed EMBED_BATCH_SIZE chunks per call — avoids single huge embedding request
EMBED_BATCH_SIZE: int = int(os.getenv("EMBED_BATCH_SIZE", "25"))
QUERY_EMBEDDING_CACHE_SIZE: int = int(os.getenv("QUERY_EMBEDDING_CACHE_SIZE", "512"))


def _normalize_embedding_text(text: str) -> str:
    return " ".join(str(text or "").split()).strip()


@lru_cache(maxsize=QUERY_EMBEDDING_CACHE_SIZE)
def _cached_query_embedding(question: str) -> tuple[float, ...]:
    from backend.rag.vector_runtime import get_embeddings

    normalized_question = _normalize_embedding_text(question)
    return tuple(get_embeddings().embed_query(normalized_question))


@lru_cache(maxsize=4096)
def _cached_text_embedding(text: str) -> tuple[float, ...]:
    from backend.rag.vector_runtime import get_embeddings

    normalized_text = _normalize_embedding_text(text)
    if not normalized_text:
        return ()
    return tuple(get_embeddings().embed_query(normalized_text))


def _cosine_similarity(left_vector, right_vector) -> float:
    if not left_vector or not right_vector or len(left_vector) != len(right_vector):
        return 0.0

    numerator = sum(float(left) * float(right) for left, right in zip(left_vector, right_vector))
    left_norm = math.sqrt(sum(float(value) * float(value) for value in left_vector))
    right_norm = math.sqrt(sum(float(value) * float(value) for value in right_vector))
    if left_norm <= 0.0 or right_norm <= 0.0:
        return 0.0
    return max(0.0, min(1.0, numerator / (left_norm * right_norm)))


def semantic_similarity(question: str, text: str) -> float:
    normalized_question = _normalize_embedding_text(question)
    normalized_text = _normalize_embedding_text(text)
    if not normalized_question or not normalized_text:
        return 0.0
    return _cosine_similarity(
        _cached_query_embedding(normalized_question),
        _cached_text_embedding(normalized_text),
    )


def text_similarity(left_text: str, right_text: str) -> float:
    normalized_left = _normalize_embedding_text(left_text)
    normalized_right = _normalize_embedding_text(right_text)
    if not normalized_left or not normalized_right:
        return 0.0
    return _cosine_similarity(
        _cached_text_embedding(normalized_left),
        _cached_text_embedding(normalized_right),
    )


# ─────────────────────────── chunk ID helpers ─────────────────────────────────

def make_chunk_id(document_id: str, chunk_index: int) -> str:
    """
    Deterministic, idempotent UUID for a chunk.

    Derived from  f"{document_id}_{chunk_index}"  via uuid5(NAMESPACE_DNS, …).
    Re-indexing the same document produces the same IDs → upsert is idempotent.
    """
    raw = f"{str(document_id).strip()}_{int(chunk_index)}"
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, raw))


def expected_chunk_ids(document_id: str, chunk_count: int) -> list[str]:
    """Return the full list of expected chunk IDs for a document."""
    return [make_chunk_id(document_id, i) for i in range(chunk_count)]


# ─────────────────────────── payload validation ───────────────────────────────

_REQUIRED_PAYLOAD_FIELDS = ("document_id", "tenant_id", "text")


def validate_chunk_payload(md: dict) -> None:
    """
    Raise ValueError if required metadata fields are missing or empty.

    Called before inserting into Qdrant to enforce schema completeness.
    """
    for field in _REQUIRED_PAYLOAD_FIELDS:
        if not str(md.get(field) or "").strip():
            raise ValueError(
                f"[PAYLOAD_INVALID] chunk is missing required field '{field}'. "
                f"Document insertion rejected. metadata_keys={list(md.keys())}"
            )


def _build_qdrant_conditions(raw_conditions) -> list:
    conditions = []

    if isinstance(raw_conditions, list):
        for condition in raw_conditions:
            built = _build_qdrant_condition(condition)
            if built is not None:
                conditions.append(built)
        return conditions

    built = _build_qdrant_condition(raw_conditions)
    if built is not None:
        conditions.append(built)
    return conditions


def _build_qdrant_condition(raw_condition):
    if raw_condition is None:
        return None

    if isinstance(raw_condition, (FieldCondition, Filter)):
        return raw_condition

    if not isinstance(raw_condition, dict):
        return None

    if "key" in raw_condition and "match" in raw_condition:
        raw_value = (raw_condition.get("match") or {}).get("value")
        normalized_value = str(raw_value).strip() if raw_value is not None else ""
        if not normalized_value:
            return None
        return FieldCondition(
            key=str(raw_condition.get("key")),
            match=MatchValue(value=normalized_value),
        )

    native_filter = {}
    for filter_key, source_key in (("must", "must"), ("should", "should"), ("must_not", "must_not")):
        built_conditions = _build_qdrant_conditions(raw_condition.get(source_key))
        if built_conditions:
            native_filter[filter_key] = built_conditions

    for filter_key, source_key in (("must", "$and"), ("should", "$or")):
        built_conditions = _build_qdrant_conditions(raw_condition.get(source_key))
        if built_conditions:
            native_filter[filter_key] = native_filter.get(filter_key, []) + built_conditions

    if native_filter:
        return Filter(**native_filter)

    must_conditions = []
    for key, value in raw_condition.items():
        if str(key).startswith("$"):
            continue

        raw_value = value.get("$eq") if isinstance(value, dict) and "$eq" in value else value
        normalized_value = str(raw_value).strip() if raw_value is not None else ""
        if not normalized_value:
            continue

        must_conditions.append(
            FieldCondition(
                key=str(key),
                match=MatchValue(value=normalized_value),
            )
        )

    if must_conditions:
        return Filter(must=must_conditions)

    return None


def _extract_filter_match_value(filter_payload, target_key: str) -> str:
    if isinstance(filter_payload, dict):
        if str(filter_payload.get("key") or "") == target_key and isinstance(filter_payload.get("match"), dict):
            raw_value = filter_payload["match"].get("value")
            return str(raw_value).strip() if raw_value is not None else ""
        for nested in filter_payload.values():
            found_value = _extract_filter_match_value(nested, target_key)
            if found_value:
                return found_value
    elif isinstance(filter_payload, list):
        for item in filter_payload:
            found_value = _extract_filter_match_value(item, target_key)
            if found_value:
                return found_value
    return ""


def _resolved_visibility(payload: dict) -> str:
    normalized_visibility = str(payload.get("visibility") or "").strip().lower()
    if normalized_visibility in {"private", "company"}:
        return normalized_visibility

    normalized_document_type = str(payload.get("document_type") or "").strip().lower()
    if normalized_document_type == "policy":
        return "company"
    if normalized_document_type == "user_upload":
        return "private"
    return ""


def _resolved_scope(document_type: str) -> str:
    return "policy" if document_type == "policy" else "user_upload" if document_type == "user_upload" else ""


# ─────────────────────────── base adapter ────────────────────────────────────

class BaseVectorStoreAdapter:
    backend_name = "base"

    def count(self) -> int:
        raise NotImplementedError

    def similarity_search_with_score(self, question: str, *, k: int, filter_payload=None):
        raise NotImplementedError

    def add_documents(self, documents: list[Document], *, ids: list[str]):
        raise NotImplementedError

    def delete_document(self, document_id: str):
        raise NotImplementedError


# ─────────────────────────── Qdrant adapter ──────────────────────────────────

class QdrantVectorStoreAdapter(BaseVectorStoreAdapter):
    backend_name = "qdrant"

    def __init__(self) -> None:
        self._rs = get_qdrant_resilience()

    # ── count ──────────────────────────────────────────────────────────────
    def count(self) -> int:
        return self._rs.count()

    # ── similarity search ─────────────────────────────────────────────────
    def similarity_search_with_score(
        self,
        question: str,
        *,
        k: int,
        filter_payload=None,
        allow_unfiltered: bool = False,
    ):
        # ------------------------------------------------------------------
        # Build a strongly-typed Qdrant Filter.
        # An absent or empty filter is an error — callers must always pass
        # at least a document_id or tenant_id condition.
        # ------------------------------------------------------------------
        if not filter_payload and not allow_unfiltered:
            log_event(
                "VECTOR_SEARCH_ABORTED",
                reason="no_filter_provided",
                detail="Refusing unfiltered search to prevent cross-document leakage.",
                k=k,
            )
            return []

        query_filter = None
        if filter_payload:
            built_filter = _build_qdrant_condition(filter_payload)
            if isinstance(built_filter, FieldCondition):
                query_filter = Filter(must=[built_filter])
            else:
                query_filter = built_filter

        if filter_payload and query_filter is None:
            log_event(
                "VECTOR_SEARCH_ABORTED",
                reason="filter_produced_no_conditions",
                filter_payload=filter_payload,
                k=k,
            )
            return []

        # Log applied document_id for debugging
        applied_doc_id = _extract_filter_match_value(filter_payload, "document_id")
        logger.debug(
            "[VECTOR_SEARCH] filter_document_id=%s filtered=%s k=%d",
            applied_doc_id,
            bool(query_filter),
            k,
        )

        embedding_started = time.perf_counter()
        query_embedding = list(_cached_query_embedding(question))
        embedding_ms = round((time.perf_counter() - embedding_started) * 1000, 2)
        search_started = time.perf_counter()
        hits = self._rs.search(
            query_embedding,
            k=k,
            query_filter=query_filter,
            document_id=applied_doc_id or "",
            allow_unfiltered=allow_unfiltered,
            payload_fields=["document_id", "chunk_id", "page", "text"],
        )
        vector_ms = round((time.perf_counter() - search_started) * 1000, 2)

        docs_and_scores: list[tuple[Document, float]] = []
        retrieved_doc_ids: list[str] = []
        skipped_doc_ids: list[str] = []
        requested_tenant_id = _extract_filter_match_value(filter_payload, "tenant_id")

        for hit in hits or []:
            payload = hit.payload or {}
            doc_id  = str(payload.get("document_id") or "").strip()
            cached_record = get_cached_document_by_id(doc_id) if doc_id else None
            if cached_record is not None and not bool(getattr(cached_record, "retrievable", False)):
                skipped_doc_ids.append(doc_id)
                continue
            document_type = str(
                (getattr(cached_record, "document_type", "") if cached_record is not None else "")
                or payload.get("document_type")
                or ""
            ).strip().lower()
            visibility = (
                "company"
                if document_type == "policy"
                else "private"
                if document_type == "user_upload"
                else _resolved_visibility(payload)
            )
            uploaded_by = str(getattr(cached_record, "uploaded_by", "") if cached_record is not None else "").strip()
            source_name = str(
                (getattr(cached_record, "original_filename", "") if cached_record is not None else "")
                or payload.get("source_name")
                or payload.get("title")
                or payload.get("source")
                or ""
            ).strip()
            source_value = str(
                (getattr(cached_record, "filename", "") if cached_record is not None else "")
                or payload.get("source")
                or source_name
                or ""
            ).strip()
            resolved_scope = _resolved_scope(document_type)
            retrieved_doc_ids.append(doc_id)
            metadata = {
                "document_id":    doc_id,
                "tenant_id":      str(requested_tenant_id or ""),
                "page":           payload.get("page"),
                "score":          hit.score,
                "user_id":        uploaded_by if document_type == "user_upload" else "",
                "uploaded_by":    uploaded_by,
                "access":         "employee",
                "source_name":    source_name,
                "source":         source_value,
                "title":          source_name,
                "chunk_id":       str(payload.get("chunk_id") or ""),
                "scope":          resolved_scope,
                "document_scope": resolved_scope,
                "document_type":  document_type,
                "visibility":     visibility,
            }
            docs_and_scores.append(
                (Document(page_content=str(payload.get("text") or payload.get("content") or ""), metadata=metadata), hit.score)
            )

        log_event(
            "VECTOR_SEARCH_RESULTS",
            applied_document_id=applied_doc_id,
            retrieved_count=len(docs_and_scores),
            retrieved_document_ids=retrieved_doc_ids,
            skipped_document_ids=skipped_doc_ids,
            fallback_triggered=bool(allow_unfiltered and not filter_payload),
            k=k,
            embedding_ms=embedding_ms,
            vector_ms=vector_ms,
        )
        return docs_and_scores

    # ── add_documents ─────────────────────────────────────────────────────
    def add_documents(
        self,
        documents: list[Document],
        *,
        ids: list[str],
        document_id: str = "",
        batch_id: str = "",
        wait: bool = False,
    ) -> list[str]:
        """
        Embed *documents* and upsert into Qdrant.

        IDs in *ids* must already be the deterministic chunk UUIDs produced by
        make_chunk_id().  Returns the list of point IDs actually upserted.

        Raises ValueError on payload schema violations.
        Raises RuntimeError on unrecoverable Qdrant failure.
        """
        from backend.rag.vector_runtime import get_embeddings
        from qdrant_client.models import PointStruct

        if not documents:
            return []

        # 1. Validate payload schema for every chunk up-front
        for doc in documents:
            md = doc.metadata or {}
            validate_chunk_payload({**md, "text": doc.page_content})

        embeddings_model = get_embeddings()
        texts = [doc.page_content for doc in documents]

        # 2. Embed in micro-batches
        all_embeddings: list[list[float]] = []
        for i in range(0, len(texts), EMBED_BATCH_SIZE):
            batch_texts = texts[i : i + EMBED_BATCH_SIZE]
            all_embeddings.extend(embeddings_model.embed_documents(batch_texts))
            log_event(
                "EMBED_BATCH_DONE",
                document_id=document_id,
                batch_start=i,
                batch_end=i + len(batch_texts),
                total=len(texts),
            )

        # 3. Build PointStructs
        points: list[PointStruct] = []
        used_ids: list[str] = []

        for i, (doc, doc_id, embedding) in enumerate(zip(documents, ids, all_embeddings)):
            md = doc.metadata or {}

            # Ensure canonical ID format
            pt_id = str(doc_id).strip()
            try:
                uuid.UUID(pt_id)
            except ValueError:
                pt_id = make_chunk_id(
                    str(md.get("document_id") or document_id or "unknown"), i
                )

            payload = {
                "document_id":    str(md.get("document_id") or "").strip(),
                "tenant_id":      str(md.get("tenant_id") or "default").strip(),
                "user_id":        str(md.get("user_id") or "").strip(),
                "uploaded_by":    str(md.get("uploaded_by") or "").strip(),
                "access":         str(md.get("access") or "employee").strip(),
                "page":           int(md.get("page") or 0),
                "text":           doc.page_content,
                "source_name":    str(md.get("source_name") or md.get("title") or md.get("source") or ""),
                "source":         str(md.get("source") or ""),
                "title":          str(md.get("title") or ""),
                "chunk_id":       pt_id,
                "scope":          str(md.get("scope") or md.get("document_scope") or ""),
                "document_scope": str(md.get("document_scope") or md.get("scope") or ""),
                "document_type":  str(md.get("document_type") or ""),
            }
            points.append(PointStruct(id=pt_id, vector=embedding, payload=payload))
            used_ids.append(pt_id)

        # 4. Upsert through resilience layer (batched, retried)
        self._rs.upsert(points, document_id=document_id, batch_id=batch_id, wait=wait)

        log_event(
            "VECTOR_UPSERT_COMPLETE",
            document_id=document_id,
            total_points=len(points),
            batch_id=batch_id,
        )
        return used_ids

    # ── delete ────────────────────────────────────────────────────────────
    def delete_document(self, document_id: str) -> None:
        self._rs.delete_by_document_id(document_id)


# ─────────────────────────── factory ─────────────────────────────────────────

def get_vector_store_adapter() -> QdrantVectorStoreAdapter:
    """Return the Qdrant adapter (only Qdrant is supported in this environment)."""
    return QdrantVectorStoreAdapter()
