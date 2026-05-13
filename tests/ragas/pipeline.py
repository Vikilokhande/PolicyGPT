"""
pipeline.py — HTTP helpers for PolicyGPT Ragas evaluation.

Provides two thin wrappers around the live PolicyGPT API:

* ``get_jwt_token(username, password)``  → authenticates via ``/auth/login``
  and returns the JWT string.
* ``ask_question(question, token)``      → sends a question to ``/ask`` and
  returns ``{"answer": str, "contexts": list[str]}``.

Both functions include **3-attempt retry logic** with exponential back-off so
that transient network hiccups don't fail the entire evaluation run.

The ``/ask`` endpoint returns Server-Sent Events (SSE).  We stream the
response, parse each SSE event, and extract the final ``complete`` event
which contains the answer payload with ``answer`` and ``sources``.
"""

from __future__ import annotations

import json
import logging
import os
import time
from typing import Any

import requests
from dotenv import load_dotenv

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
load_dotenv()

API_BASE_URL: str = os.getenv("POLICYGPT_API_URL", "http://localhost:8000")
MAX_RETRIES: int = 3
BACKOFF_FACTOR: float = 1.5  # seconds; doubles on each retry
# The RAG pipeline can be slow (retrieval + LLM generation), so we use a
# generous timeout.  Individual per-question latency is tested separately.
ASK_TIMEOUT: float = 120.0

logger = logging.getLogger(__name__)


class PipelineError(Exception):
    """Raised when the PolicyGPT API returns an unrecoverable error."""


# ---------------------------------------------------------------------------
# SSE parser
# ---------------------------------------------------------------------------

def _parse_sse_response(response: requests.Response) -> dict[str, Any]:
    """
    Parse the SSE stream returned by ``/ask`` and extract the answer payload
    from the ``complete`` event.

    The SSE format is::

        event: status
        data: {"type":"status", ...}

        event: token
        data: {"type":"token", "token":"...", ...}

        event: complete
        data: {"type":"complete", "answer":"...", "answer_payload":{...}, ...}

    We collect all token chunks to reconstruct the streamed answer, and
    prefer the final ``complete`` event's structured payload when available.
    """
    answer_text = ""
    answer_payload: dict[str, Any] = {}
    token_chunks: list[str] = []
    sources: list = []

    # The response may come as streamed or buffered text.  We parse
    # line-by-line looking for SSE event/data pairs.
    current_event = ""
    for line in response.text.splitlines():
        line = line.strip()
        if line.startswith("event:"):
            current_event = line.split(":", 1)[1].strip()
        elif line.startswith("data:"):
            data_str = line.split(":", 1)[1].strip()
            try:
                data = json.loads(data_str)
            except json.JSONDecodeError:
                continue

            if current_event == "token":
                # Accumulate streamed tokens.
                chunk = data.get("token") or data.get("chunk") or ""
                if chunk:
                    token_chunks.append(chunk)

            elif current_event == "complete":
                # The complete event carries the final answer payload.
                nested = data.get("answer_payload") or {}
                answer_text = (
                    nested.get("answer")
                    or data.get("answer")
                    or ""
                )
                sources = (
                    nested.get("sources")
                    or data.get("sources")
                    or []
                )
                answer_payload = nested or data

            elif current_event == "error":
                error_msg = data.get("message", "Unknown streaming error")
                logger.warning("SSE error event: %s", error_msg)

    # If we got no complete event, reconstruct from tokens.
    if not answer_text and token_chunks:
        answer_text = "".join(token_chunks)

    # If the response was actually plain JSON (non-SSE), try parsing it.
    if not answer_text and not token_chunks:
        try:
            data = response.json()
            answer_text = str(data.get("answer", "")).strip()
            sources = data.get("sources") or []
        except (json.JSONDecodeError, ValueError):
            pass

    return {"answer": answer_text.strip(), "sources": sources}


# ---------------------------------------------------------------------------
# Internal retry wrapper
# ---------------------------------------------------------------------------

def _request_with_retry(
    method: str,
    url: str,
    *,
    headers: dict[str, str] | None = None,
    json_body: dict[str, Any] | None = None,
    timeout: float = 30.0,
    stream: bool = False,
) -> requests.Response:
    """
    Execute an HTTP request with up to *MAX_RETRIES* attempts.

    Retries on connection errors and 5xx server errors.  Raises
    ``PipelineError`` with a human-readable message if all attempts fail.
    """
    last_exc: Exception | None = None

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            resp = requests.request(
                method,
                url,
                headers=headers,
                json=json_body,
                timeout=timeout,
                stream=stream,
            )

            # For streamed responses, read the full body before checking
            # status so we don't leave connections dangling.
            if stream:
                _ = resp.text

            # Don't retry client errors (4xx) — they won't self-heal.
            if 400 <= resp.status_code < 500:
                detail = ""
                try:
                    detail = resp.json().get("detail", resp.text[:200])
                except Exception:
                    detail = resp.text[:200]
                raise PipelineError(
                    f"Client error {resp.status_code} from {url}: {detail}"
                )

            # Retry on server errors (5xx).
            if resp.status_code >= 500:
                logger.warning(
                    "Attempt %d/%d — server error %d from %s",
                    attempt,
                    MAX_RETRIES,
                    resp.status_code,
                    url,
                )
                last_exc = PipelineError(
                    f"Server error {resp.status_code} from {url}"
                )
                time.sleep(BACKOFF_FACTOR * attempt)
                continue

            return resp

        except requests.ConnectionError as exc:
            logger.warning(
                "Attempt %d/%d — connection error to %s: %s",
                attempt,
                MAX_RETRIES,
                url,
                exc,
            )
            last_exc = exc
            time.sleep(BACKOFF_FACTOR * attempt)

        except requests.Timeout as exc:
            logger.warning(
                "Attempt %d/%d — timeout reaching %s: %s",
                attempt,
                MAX_RETRIES,
                url,
                exc,
            )
            last_exc = exc
            time.sleep(BACKOFF_FACTOR * attempt)

        except PipelineError:
            # Client errors should propagate immediately, not retry.
            raise

    raise PipelineError(
        f"All {MAX_RETRIES} attempts to {url} failed.  "
        f"Last error: {last_exc}"
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def get_jwt_token(username: str, password: str) -> str:
    """
    Authenticate against ``/auth/login`` and return the raw JWT token.

    The PolicyGPT login endpoint returns a JSON body that includes a ``token``
    field (not ``access_token``).

    Raises
    ------
    PipelineError
        If authentication fails or the server is unreachable after retries.
    """
    url = f"{API_BASE_URL}/auth/login"
    resp = _request_with_retry(
        "POST",
        url,
        json_body={"username": username, "password": password},
    )
    data = resp.json()

    # The login endpoint nests the JWT under the key "token".
    token = data.get("token")
    if not token:
        raise PipelineError(
            f"Login succeeded (HTTP {resp.status_code}) but the response "
            f"does not contain a 'token' field.  Keys returned: {list(data.keys())}"
        )

    return token


def ask_question(question: str, token: str) -> dict[str, Any]:
    """
    Send *question* to ``/ask`` and return a normalised response dict.

    The ``/ask`` endpoint returns an SSE (Server-Sent Events) stream.  We
    parse the full stream, extract the ``complete`` event payload, and return
    a normalised dict.

    Returns
    -------
    dict
        ``{"answer": str, "contexts": list[str]}`` where *contexts* is the
        list of retrieved chunk texts that the backend used to ground the
        answer.
    """
    url = f"{API_BASE_URL}/ask"
    headers = {
        "Authorization": f"Bearer {token}",
        # Request SSE explicitly so the backend always uses the streaming
        # code path (which is the production path).
        "Accept": "text/event-stream",
    }
    resp = _request_with_retry(
        "POST",
        url,
        headers=headers,
        json_body={"question": question},
        timeout=ASK_TIMEOUT,
        stream=True,
    )

    parsed = _parse_sse_response(resp)
    answer: str = str(parsed.get("answer", "")).strip()

    # Extract textual contexts from the sources list.
    raw_sources = parsed.get("sources") or []
    contexts: list[str] = []
    for src in raw_sources:
        if isinstance(src, dict):
            # Prefer "content", fall back to "page_content", then stringify
            # the whole dict for context.
            text = (
                src.get("content")
                or src.get("page_content")
                or src.get("text")
                or ""
            )
            if text:
                contexts.append(str(text).strip())
            else:
                # If no text content, use document name + page as context
                # reference (still better than nothing for recall metrics).
                doc_name = src.get("document_name", "")
                page = src.get("page")
                if doc_name:
                    ref = f"{doc_name} page {page}" if page else doc_name
                    contexts.append(ref)
        elif isinstance(src, str) and src.strip():
            contexts.append(src.strip())

    return {"answer": answer, "contexts": contexts}
