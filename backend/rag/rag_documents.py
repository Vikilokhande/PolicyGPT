import json
from pathlib import Path

from sqlalchemy.orm import Session

from backend.pdf_utils import create_highlighted_pdf
from backend.services.document_runtime_cache import (
    get_cached_document_by_filename,
    get_cached_document_by_id,
    get_cached_document_by_original_filename,
    get_cached_documents_by_ids,
)
from backend.services.document_service import (
    get_document_by_filename,
    get_document_by_id,
    get_document_by_original_filename,
    get_documents_by_ids,
)

from .logging_utils import logger
from .normalization import normalize_document_id, source_name
from .rag_query_models import page_number


def document_record_for_result(document, db: Session | None = None, record_map=None):
    if not document:
        return None

    try:
        document_id = normalize_document_id(document.metadata.get("document_id"))
        if record_map and document_id in record_map:
            return record_map[document_id]

        if document_id:
            record = get_cached_document_by_id(document_id)
            if record:
                return record
            record = get_document_by_id(document_id, db=db)
            if record:
                return record

        source = document.metadata.get("source")
        if source:
            resolved_name = Path(source).name
            return (
                get_cached_document_by_filename(resolved_name)
                or get_cached_document_by_original_filename(resolved_name)
                or get_document_by_filename(resolved_name, db=db)
                or get_document_by_original_filename(resolved_name, db=db)
            )
    except Exception:
        logger.exception("Could not resolve document metadata for query result.")

    return None


def document_record_map(documents, db: Session | None = None):
    document_ids = {
        normalize_document_id(document.metadata.get("document_id"))
        for document in documents or []
        if document
    }
    document_ids.discard("")
    if not document_ids:
        return {}

    try:
        cached_map = get_cached_documents_by_ids(document_ids)
        if len(cached_map) == len(document_ids):
            return cached_map
        if db is None:
            return cached_map
        db_map = get_documents_by_ids(document_ids, db=db)
        if db_map:
            merged_map = dict(cached_map)
            merged_map.update(db_map)
            return merged_map
        return cached_map
    except Exception:
        logger.exception("Could not bulk-load document metadata for query results.")
        return {}


def resolved_document_name(document, document_record=None):
    if document_record and document_record.original_filename:
        return document_record.original_filename
    if not document:
        return None
    return document.metadata.get("source_name") or source_name(document.metadata.get("source"))


def resolved_source_link(document, document_record=None):
    if document_record and document_record.url:
        return document_record.url
    if not document:
        return None
    return document.metadata.get("source_url") or None


def document_details(document, db: Session | None = None):
    return document_details_with_options(document, db=db, with_highlight=True)


def document_details_with_options(document, db: Session | None = None, with_highlight: bool = True):
    if not document:
        return {
            "document_name": None,
            "document_id": None,
            "page_number": None,
            "highlighted_pdf_path": None,
            "highlight_boxes": [],
            "source_link": None,
        }

    document_record = document_record_for_result(document, db=db)
    highlighted_pdf_path, highlight_boxes = None, []
    if with_highlight:
        try:
            highlighted_pdf_path, highlight_boxes = create_highlighted_pdf(
                document.metadata.get("source", ""),
                document.metadata.get("page", 0),
                document.page_content,
            )
        except Exception:
            highlighted_pdf_path, highlight_boxes = None, []

    return {
        "document_name": resolved_document_name(document, document_record),
        "document_id": normalize_document_id(document.metadata.get("document_id") or getattr(document_record, "id", "")),
        "page_number": page_number(document),
        "highlighted_pdf_path": highlighted_pdf_path or resolved_source_link(document, document_record),
        "highlight_boxes": highlight_boxes,
        "source_link": resolved_source_link(document, document_record),
    }


def sources_payload(documents, db: Session | None = None):
    if not documents:
        return []

    record_map = document_record_map(documents, db=db)
    resolved = {
        resolved_document_name(document, document_record_for_result(document, db=db, record_map=record_map))
        for document in documents
        if document
    }
    return sorted(source for source in resolved if source)


def response_headers(details, sources):
    return {
        "X-Document-Name": details["document_name"] or "",
        "X-Document-Id": details["document_id"] or "",
        "X-Page-Number": str(details["page_number"] or ""),
        "X-Highlighted-Pdf-Path": details["highlighted_pdf_path"] or "",
        "X-Source-Link": details["source_link"] or "",
        "X-Highlight-Boxes": json.dumps(details["highlight_boxes"]),
        "X-Sources": json.dumps(sources),
    }
