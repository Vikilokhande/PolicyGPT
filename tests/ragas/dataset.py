"""
dataset.py — Test-case loader for PolicyGPT Ragas evaluation suite.

Provides ``load_test_cases()`` which:
  1. Tries to read the generated ``dataset.json`` (created by
     ``generate_dataset.py``).
  2. Falls back to five hardcoded, realistic, policy-domain QA pairs so the
     test suite is always runnable even before dataset generation.

Each test case is a dict with keys:
    question       — the user question string
    ground_truth   — expected / reference answer (may be empty for generated sets)
    contexts       — optional list of reference context strings
    evolution_type — simple | reasoning | multi_context
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

DATASET_PATH: Path = Path(__file__).resolve().parent / "dataset.json"

# ---------------------------------------------------------------------------
# Hardcoded fallback test cases
# ---------------------------------------------------------------------------
# These cover five critical policy domains and serve as a smoke-test baseline
# when the full synthetic dataset hasn't been generated yet.

MANUAL_TEST_CASES: list[dict[str, Any]] = [
    {
        "question": "What is the annual leave entitlement for a full-time employee?",
        "ground_truth": (
            "Full-time employees are entitled to a minimum of 21 days of paid "
            "annual leave per calendar year, subject to the company's leave "
            "policy and applicable labor regulations."
        ),
        "contexts": [],
        "evolution_type": "simple",
    },
    {
        "question": (
            "What is the process for submitting an expense reimbursement claim, "
            "and what documents are required?"
        ),
        "ground_truth": (
            "Employees must submit expense claims through the internal portal "
            "within 30 days of incurring the expense.  Required documents "
            "include original receipts, a filled expense report form, and "
            "manager approval.  Claims exceeding the threshold require "
            "additional finance department review."
        ),
        "contexts": [],
        "evolution_type": "reasoning",
    },
    {
        "question": "What is the notice period required for employee resignation?",
        "ground_truth": (
            "The standard notice period for resignation is 30 calendar days "
            "for regular employees and 90 calendar days for senior management "
            "and key personnel, unless otherwise specified in the individual "
            "employment contract."
        ),
        "contexts": [],
        "evolution_type": "simple",
    },
    {
        "question": (
            "What actions are considered violations of the code of conduct "
            "and what are the disciplinary consequences?"
        ),
        "ground_truth": (
            "Violations include harassment, discrimination, theft, fraud, "
            "substance abuse on premises, and unauthorized disclosure of "
            "confidential information.  Consequences range from verbal "
            "warnings and written reprimands to suspension and termination, "
            "depending on severity and recurrence."
        ),
        "contexts": [],
        "evolution_type": "reasoning",
    },
    {
        "question": (
            "What is the company travel policy regarding international "
            "business trips, including per-diem allowances and booking procedures?"
        ),
        "ground_truth": (
            "International travel requires prior approval from the department "
            "head and HR.  Flights must be booked economy class through the "
            "approved travel portal.  Per-diem rates vary by destination and "
            "are published in the travel-policy annexure.  Employees must "
            "submit a post-trip expense report within 15 business days of "
            "return."
        ),
        "contexts": [],
        "evolution_type": "multi_context",
    },
]


def load_test_cases() -> list[dict[str, Any]]:
    """
    Load test cases from ``dataset.json``; fall back to hardcoded pairs.

    Returns
    -------
    list[dict[str, Any]]
        Each dict has keys: question, ground_truth, contexts, evolution_type.
    """
    if DATASET_PATH.is_file():
        try:
            raw = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
            if isinstance(raw, list) and len(raw) > 0:
                logger.info(
                    "Loaded %d test cases from %s",
                    len(raw),
                    DATASET_PATH,
                )
                return raw
        except (json.JSONDecodeError, OSError) as exc:
            logger.warning(
                "Failed to read %s (%s); falling back to manual test cases.",
                DATASET_PATH,
                exc,
            )

    logger.info(
        "dataset.json not found — using %d hardcoded manual test cases.",
        len(MANUAL_TEST_CASES),
    )
    return MANUAL_TEST_CASES
