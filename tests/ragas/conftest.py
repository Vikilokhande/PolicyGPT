"""
conftest.py — Shared pytest fixtures for the Ragas evaluation suite.

Session-scoped fixtures guarantee that authentication tokens are obtained
once per test-run (avoiding redundant HTTP round-trips) while still being
available to every test function.

Credentials are loaded from the project-root ``.env`` via python-dotenv.
"""

from __future__ import annotations

import os
import logging
from pathlib import Path

import pytest
from dotenv import load_dotenv

from .pipeline import get_jwt_token, PipelineError

# ---------------------------------------------------------------------------
# Load environment variables from project root .env
# ---------------------------------------------------------------------------
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(_PROJECT_ROOT / ".env")

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Auth token fixtures — session-scoped to avoid repeated logins
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def employee_token() -> str:
    """
    Authenticate as an *employee*-role user and return the JWT token.

    Credentials come from .env:
        RAGAS_EMPLOYEE_USERNAME / RAGAS_EMPLOYEE_PASSWORD
    """
    username = os.getenv("RAGAS_EMPLOYEE_USERNAME", "")
    password = os.getenv("RAGAS_EMPLOYEE_PASSWORD", "")
    if not username or not password:
        pytest.skip(
            "RAGAS_EMPLOYEE_USERNAME / RAGAS_EMPLOYEE_PASSWORD not set in .env"
        )
    try:
        token = get_jwt_token(username, password)
    except PipelineError as exc:
        pytest.fail(f"Employee login failed: {exc}")
    logger.info("Employee token acquired for user '%s'", username)
    return token


@pytest.fixture(scope="session")
def management_token() -> str:
    """
    Authenticate as a *management*-role user and return the JWT token.

    Credentials come from .env:
        RAGAS_MANAGEMENT_USERNAME / RAGAS_MANAGEMENT_PASSWORD
    """
    username = os.getenv("RAGAS_MANAGEMENT_USERNAME", "")
    password = os.getenv("RAGAS_MANAGEMENT_PASSWORD", "")
    if not username or not password:
        pytest.skip(
            "RAGAS_MANAGEMENT_USERNAME / RAGAS_MANAGEMENT_PASSWORD not set in .env"
        )
    try:
        token = get_jwt_token(username, password)
    except PipelineError as exc:
        pytest.fail(f"Management login failed: {exc}")
    logger.info("Management token acquired for user '%s'", username)
    return token


# ---------------------------------------------------------------------------
# Ragas LLM & Embeddings fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def ragas_llm():
    """
    Return a LangChain ChatOpenAI instance pointed at OpenRouter for Ragas
    metric computation.  Re-used across the whole session.
    """
    from langchain_openai import ChatOpenAI

    api_key = os.getenv("OPENAI_API_KEY", "")
    base_url = os.getenv("OPENAI_API_BASE", "https://openrouter.ai/api/v1")
    model = os.getenv("LLM_MODEL", "openai/gpt-4o-mini")

    if not api_key:
        pytest.skip("OPENAI_API_KEY not set — cannot instantiate Ragas LLM.")

    return ChatOpenAI(
        model=model,
        openai_api_key=api_key,
        openai_api_base=base_url,
        temperature=0.0,
        max_tokens=1024,
    )


@pytest.fixture(scope="session")
def ragas_embeddings():
    """
    Return a HuggingFace embeddings instance matching the PolicyGPT
    production embedding model.  Ragas uses this for context similarity
    metrics.
    """
    from langchain_huggingface import HuggingFaceEmbeddings

    model_name = os.getenv(
        "EMBEDDING_MODEL_NAME",
        "sentence-transformers/all-MiniLM-L6-v2",
    )

    return HuggingFaceEmbeddings(model_name=model_name)


# ---------------------------------------------------------------------------
# Test-case data fixture
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def test_cases():
    """
    Load the Ragas test-case dataset (generated or fallback).

    Returns a list of dicts with keys: question, ground_truth, contexts,
    evolution_type.
    """
    from .dataset import load_test_cases

    cases = load_test_cases()
    if not cases:
        pytest.fail("No test cases available (dataset.json missing and fallback empty).")
    return cases
