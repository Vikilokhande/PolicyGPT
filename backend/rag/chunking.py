import hashlib
import math
import re
from collections import defaultdict
from functools import lru_cache

from langchain_core.documents import Document as LangChainDocument
from langchain_text_splitters import RecursiveCharacterTextSplitter

from backend.pdf_utils import finalize_embedding_metadata, load_documents_from_storage

from .metadata import add_access_metadata, annotate_documents
from .normalization import normalize_document_id

_HEADING_PREFIX_RE = re.compile(
    r"^(?:section|chapter|appendix|annex|policy|[ivxlcdm]+[.)-]?|\d+(?:\.\d+)*[.)-]?)\b",
    re.IGNORECASE,
)
_HEADING_TERMS = {
    "approval",
    "benefit",
    "benefits",
    "definition",
    "definitions",
    "eligibility",
    "employee",
    "entitlement",
    "entitlements",
    "hr",
    "leave",
    "overview",
    "policy",
    "purpose",
    "responsibility",
    "responsibilities",
    "rule",
    "rules",
    "scope",
}
_STRUCTURED_LINE_RE = re.compile(r"^(?:[-*•]|\d+(?:\.\d+)*[.)]|\([a-z0-9]+\))\s+", re.IGNORECASE)


def _clean_text(value: str) -> str:
    return " ".join(str(value or "").split()).strip()


def _stable_id(*parts: str, prefix: str) -> str:
    normalized_parts = [str(part or "").strip() for part in parts]
    digest = hashlib.sha1("|".join(normalized_parts).encode("utf-8")).hexdigest()[:16]
    return f"{normalized_parts[0] or 'unknown'}:{prefix}:{digest}"


def _looks_like_heading(line: str) -> bool:
    normalized = _clean_text(line).strip(":-")
    if not normalized:
        return False

    words = normalized.split()
    if len(words) > 12 or len(normalized) > 120:
        return False

    if _HEADING_PREFIX_RE.match(normalized):
        return True

    if normalized.isupper() and len(words) <= 10:
        return True

    lower_line = normalized.lower()
    keyword_hits = sum(1 for term in _HEADING_TERMS if re.search(rf"\b{re.escape(term)}\b", lower_line))
    title_case_hits = sum(
        1 for word in words
        if word[:1].isalpha() and word[:1].isupper()
    )

    if keyword_hits > 0 and title_case_hits >= max(1, len(words) - 1):
        return True

    return keyword_hits >= 2 and len(words) <= 8


def _group_documents_by_document_id(documents):
    grouped_documents = defaultdict(list)

    for document in annotate_documents(documents):
        document_id = normalize_document_id((document.metadata or {}).get("document_id"))
        if not document_id:
            continue
        grouped_documents[document_id].append(document)

    for document_id in grouped_documents:
        grouped_documents[document_id].sort(
            key=lambda item: int((item.metadata or {}).get("page") or 0)
        )

    return grouped_documents


def _section_title_for_page(document) -> str:
    page_index = (document.metadata or {}).get("page")
    page_number = page_index + 1 if isinstance(page_index, int) else 1
    return f"Page {page_number}"


def _build_section_entry(document, *, title: str, content_lines, section_index: int):
    metadata = dict(getattr(document, "metadata", {}) or {})
    content = _clean_text("\n".join(content_lines))
    if not content:
        return None

    document_id = normalize_document_id(metadata.get("document_id"))
    page_index = int(metadata.get("page") or 0)
    clean_title = _clean_text(title) or _section_title_for_page(document)
    section_id = _stable_id(document_id, clean_title, str(page_index), str(section_index), prefix="section")
    metadata.update(
        {
            "document_id": document_id,
            "page": page_index,
            "page_number": page_index + 1,
            "level": "section",
            "section_id": section_id,
            "parent_section": f"{document_id}:document",
            "section_title": clean_title,
            "section": clean_title,
            "heading": clean_title,
            "is_deleted": False,
        }
    )
    return {
        "document_id": document_id,
        "section_id": section_id,
        "title": clean_title,
        "page": page_index,
        "metadata": metadata,
        "content": content,
    }


def _extract_sections(document):
    page_text = str(getattr(document, "page_content", "") or "")
    lines = [_clean_text(line) for line in page_text.splitlines()]
    lines = [line for line in lines if line]

    if not lines:
        return []

    sections = []
    current_title = _section_title_for_page(document)
    current_lines = []
    section_index = 0

    for line in lines:
        if _looks_like_heading(line):
            if current_lines:
                section_entry = _build_section_entry(
                    document,
                    title=current_title,
                    content_lines=current_lines,
                    section_index=section_index,
                )
                if section_entry:
                    sections.append(section_entry)
                    section_index += 1
            current_title = line
            current_lines = []
            continue

        current_lines.append(line)

    if current_lines:
        section_entry = _build_section_entry(
            document,
            title=current_title,
            content_lines=current_lines,
            section_index=section_index,
        )
        if section_entry:
            sections.append(section_entry)

    if sections:
        return sections

    fallback_section = _build_section_entry(
        document,
        title=_section_title_for_page(document),
        content_lines=[page_text],
        section_index=0,
    )
    return [fallback_section] if fallback_section else []


def _document_summary_text(document_id: str, source_name: str, sections) -> str:
    heading_lines = []
    excerpt_lines = []

    for section in sections[:6]:
        section_title = _clean_text(section.get("title") or "")
        if section_title and section_title not in heading_lines:
            heading_lines.append(section_title)

        excerpt = _clean_text(section.get("content") or "")[:280]
        if excerpt:
            excerpt_lines.append(excerpt)
        if len(excerpt_lines) >= 3:
            break

    summary_parts = [f"Document {source_name}"]
    if heading_lines:
        summary_parts.append("Sections: " + " | ".join(heading_lines))
    if excerpt_lines:
        summary_parts.append("Content: " + " ".join(excerpt_lines))

    return _clean_text("\n".join(summary_parts)) or f"Document {document_id}"


def _build_document_level_chunk(document_id: str, documents, sections):
    first_document = documents[0]
    metadata = dict(getattr(first_document, "metadata", {}) or {})
    metadata.update(
        {
            "document_id": document_id,
            "page": 0,
            "page_number": 1,
            "level": "document",
            "section_id": f"{document_id}:document",
            "parent_section": "",
            "section_title": metadata.get("source_name") or metadata.get("source") or f"Document {document_id}",
            "heading": metadata.get("source_name") or metadata.get("source") or f"Document {document_id}",
            "chunk_id": f"{document_id}:document",
            "is_deleted": False,
        }
    )
    return LangChainDocument(
        page_content=_document_summary_text(
            document_id,
            metadata.get("source_name") or metadata.get("source") or f"Document {document_id}",
            sections,
        ),
        metadata=metadata,
    )


def _build_section_level_chunks(sections):
    section_documents = []

    for section in sections:
        metadata = dict(section["metadata"])
        metadata.update(
            {
                "level": "section",
                "chunk_id": f"{section['section_id']}:section",
                "is_deleted": False,
            }
        )
        section_documents.append(
            LangChainDocument(
                page_content=section["content"],
                metadata=metadata,
            )
        )

    return section_documents


def _estimated_tokens(text: str) -> int:
    normalized_text = _clean_text(text)
    if not normalized_text:
        return 0
    return max(len(normalized_text.split()), math.ceil(len(normalized_text) / 4))


def _semantic_blocks(text: str) -> list[str]:
    lines = [_clean_text(line) for line in str(text or "").splitlines()]
    blocks = []
    current_block = []

    def flush_current_block():
        nonlocal current_block
        normalized_block = _clean_text("\n".join(current_block))
        if normalized_block:
            blocks.append(normalized_block)
        current_block = []

    for line in lines:
        if not line:
            flush_current_block()
            continue
        if _looks_like_heading(line):
            flush_current_block()
            current_block = [line]
            continue
        if _STRUCTURED_LINE_RE.match(line) and current_block:
            flush_current_block()
            current_block = [line]
            continue
        current_block.append(line)

    flush_current_block()
    return blocks or ([_clean_text(text)] if _clean_text(text) else [])


def _build_paragraph_chunks(sections):
    splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        chunk_size=650,
        chunk_overlap=80,
        separators=[
            "\n\n",
            "\n- ",
            "\n* ",
            "\n• ",
            "\n1. ",
            "\n2. ",
            "\n3. ",
            "\n(a) ",
            "\n(b) ",
            "\n",
            "; ",
            ". ",
            " ",
            "",
        ],
    )
    paragraph_documents = []

    for section in sections:
        base_metadata = dict(section["metadata"])
        base_metadata.update(
            {
                "level": "paragraph",
                "parent_section": section["section_id"],
                "section_id": section["section_id"],
                "section_title": section["title"],
                "heading": section["title"],
                "is_deleted": False,
            }
        )
        section_content = _clean_text(section["content"])
        semantic_blocks = _semantic_blocks(section_content)
        is_protected_section = bool(
            re.search(r"\b(entitlement|entitlements|rule|rules)\b", f"{section['title']} {section_content}", re.IGNORECASE)
            or _estimated_tokens(section_content) <= 850
        )
        if is_protected_section:
            paragraph_documents.append(
                LangChainDocument(
                    page_content=section_content,
                    metadata=base_metadata,
                )
            )
            continue

        for block in semantic_blocks:
            block_document = LangChainDocument(
                page_content=block,
                metadata=dict(base_metadata),
            )
            if _estimated_tokens(block) <= 850:
                paragraph_documents.append(block_document)
                continue
            paragraph_documents.extend(splitter.split_documents([block_document]))

    return paragraph_documents


def split_policy_documents(documents):
    grouped_documents = _group_documents_by_document_id(documents)
    hierarchical_documents = []

    for document_id, document_pages in grouped_documents.items():
        sections = []
        for page_document in document_pages:
            sections.extend(_extract_sections(page_document))

        if not sections:
            continue

        hierarchical_documents.append(
            _build_document_level_chunk(document_id, document_pages, sections)
        )
        hierarchical_documents.extend(_build_section_level_chunks(sections))
        hierarchical_documents.extend(_build_paragraph_chunks(sections))

    return add_access_metadata(hierarchical_documents)


def load_policy_documents():
    return load_documents_from_storage()


def load_policy_chunks():
    documents, loaded_filenames, failed_filenames = load_policy_documents()
    chunks = split_policy_documents(documents)
    return finalize_embedding_metadata(chunks, loaded_filenames, failed_filenames)


@lru_cache(maxsize=1)
def get_policy_chunks():
    return tuple(load_policy_chunks())
