"""
generate_dataset.py — Synthetic test-set generator for PolicyGPT Ragas evaluation.

Uses Ragas TestsetGenerator backed by OpenRouter (GPT-4o-mini) to read every
PDF in ``uploads/``, synthesise 15 QA pairs across three difficulty tiers
(simple / reasoning / multi_context), and persist the result to
``tests/ragas/dataset.json`` for deterministic, repeatable evaluation runs.

Run once before the test suite:
    python -m tests.ragas.generate_dataset
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------
# Load the project-root .env so OPENAI_API_KEY / OPENAI_API_BASE are available.
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(_PROJECT_ROOT / ".env")

OPENROUTER_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
OPENROUTER_BASE_URL: str = os.getenv("OPENAI_API_BASE", "https://openrouter.ai/api/v1")
LLM_MODEL: str = os.getenv("LLM_MODEL", "openai/gpt-4o-mini")
UPLOADS_DIR: Path = _PROJECT_ROOT / "uploads"
OUTPUT_PATH: Path = Path(__file__).resolve().parent / "dataset.json"

# Number of synthetic QA pairs to produce.
TARGET_TEST_CASES: int = 15


def _load_pdf_texts() -> list[str]:
    """Read every PDF in *uploads/* and return a flat list of page texts."""
    try:
        from pypdf import PdfReader
    except ImportError:
        print("ERROR: pypdf is not installed.  Run:  pip install pypdf")
        sys.exit(1)

    if not UPLOADS_DIR.is_dir():
        print(f"ERROR: uploads directory not found at {UPLOADS_DIR}")
        sys.exit(1)

    pdf_files = sorted(UPLOADS_DIR.glob("*.pdf"))
    if not pdf_files:
        print(f"ERROR: No PDF files found in {UPLOADS_DIR}")
        sys.exit(1)

    pages: list[str] = []
    for pdf_path in pdf_files:
        try:
            reader = PdfReader(str(pdf_path))
            for page in reader.pages:
                text = (page.extract_text() or "").strip()
                if text:
                    pages.append(text)
            print(f"  ✓ Loaded {len(reader.pages)} pages from {pdf_path.name}")
        except Exception as exc:
            print(f"  ✗ Failed to read {pdf_path.name}: {exc}")

    if not pages:
        print("ERROR: Could not extract any text from the uploaded PDFs.")
        sys.exit(1)

    return pages


def _build_langchain_documents(texts: list[str]):
    """Wrap raw page strings into LangChain Document objects."""
    from langchain_core.documents import Document

    return [Document(page_content=t) for t in texts]


def _get_openrouter_llm():
    """Return a ChatOpenAI instance pointed at OpenRouter."""
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        model=LLM_MODEL,
        openai_api_key=OPENROUTER_API_KEY,
        openai_api_base=OPENROUTER_BASE_URL,
        temperature=0.4,
        max_tokens=2048,
    )


def _get_openrouter_embeddings():
    """Return an OpenAI-compatible embeddings wrapper for OpenRouter."""
    from langchain_openai import OpenAIEmbeddings

    return OpenAIEmbeddings(
        model="text-embedding-3-small",
        openai_api_key=OPENROUTER_API_KEY,
        openai_api_base=OPENROUTER_BASE_URL,
    )


def _generate_testset(documents) -> list[dict[str, Any]]:
    """
    Call Ragas TestsetGenerator to produce *TARGET_TEST_CASES* synthetic QA pairs.

    Distribution:
        50 % simple           → single-hop factoid lookups
        30 % reasoning        → require inference over a single chunk
        20 % multi_context    → need evidence from ≥2 chunks

    Falls back to a lightweight prompt-based generator when the Ragas
    TestsetGenerator API has breaking changes between versions.
    """
    try:
        # Ragas ≥ 0.1.x API
        from ragas.testset.generator import TestsetGenerator
        from ragas.testset.evolutions import simple, reasoning, multi_context

        generator_llm = _get_openrouter_llm()
        critic_llm = _get_openrouter_llm()
        embeddings = _get_openrouter_embeddings()

        generator = TestsetGenerator.from_langchain(
            generator_llm=generator_llm,
            critic_llm=critic_llm,
            embeddings=embeddings,
        )

        testset = generator.generate_with_langchain_docs(
            documents,
            test_size=TARGET_TEST_CASES,
            distributions={
                simple: 0.50,
                reasoning: 0.30,
                multi_context: 0.20,
            },
        )

        # Convert the Ragas TestDataset into plain dicts.
        df = testset.to_pandas()
        rows: list[dict[str, Any]] = []
        for _, row in df.iterrows():
            rows.append(
                {
                    "question": str(row.get("question", "")),
                    "ground_truth": str(row.get("ground_truth", row.get("answer", ""))),
                    "contexts": list(row.get("contexts", [])),
                    "evolution_type": str(row.get("evolution_type", "simple")),
                }
            )
        return rows

    except (ImportError, AttributeError, TypeError) as exc:
        # Ragas 0.2.x changed the public surface — fall back to LLM-prompted generation.
        print(f"  ⚠  Ragas TestsetGenerator unavailable ({exc}); using LLM fallback.")
        return _llm_fallback_generate(documents)


def _llm_fallback_generate(documents) -> list[dict[str, Any]]:
    """
    Lightweight fallback: ask the LLM to produce QA pairs directly from
    concatenated document text.  This is used when the Ragas TestsetGenerator
    API is incompatible with the installed version.
    """
    llm = _get_openrouter_llm()

    # Concatenate the first ~12 000 chars of document text for the prompt.
    full_text = "\n\n".join(doc.page_content for doc in documents)[:12000]

    prompt = (
        "You are an expert QA generator for enterprise HR policy documents.\n\n"
        f"Given the following policy document text, generate exactly {TARGET_TEST_CASES} "
        "question-answer pairs.  Use this JSON format for EACH pair:\n"
        '{"question": "...", "ground_truth": "...", "contexts": [], "evolution_type": "simple|reasoning|multi_context"}\n\n'
        f"Distribution: 50% simple, 30% reasoning, 20% multi_context.\n\n"
        f"Document text:\n{full_text}\n\n"
        "Return ONLY a JSON array of objects, no markdown fences."
    )

    response = llm.invoke(prompt)
    content = response.content if hasattr(response, "content") else str(response)

    # Strip markdown fences if present.
    content = content.strip()
    if content.startswith("```"):
        content = "\n".join(content.split("\n")[1:])
    if content.endswith("```"):
        content = "\n".join(content.split("\n")[:-1])

    try:
        return json.loads(content.strip())
    except json.JSONDecodeError:
        print("ERROR: LLM returned invalid JSON.  Raw output saved to dataset_raw.txt.")
        (Path(__file__).resolve().parent / "dataset_raw.txt").write_text(content, encoding="utf-8")
        sys.exit(1)


def _print_summary(rows: list[dict[str, Any]]) -> None:
    """Print a nicely formatted table of the generated questions."""
    print("\n" + "=" * 88)
    print(f"  Generated {len(rows)} test cases")
    print("=" * 88)
    print(f"  {'#':<4} {'Type':<16} {'Question':<66}")
    print("-" * 88)
    for idx, row in enumerate(rows, start=1):
        q = row["question"][:62] + "…" if len(row["question"]) > 62 else row["question"]
        print(f"  {idx:<4} {row.get('evolution_type', 'unknown'):<16} {q:<66}")
    print("=" * 88)

    # Distribution breakdown
    from collections import Counter
    dist = Counter(r.get("evolution_type", "unknown") for r in rows)
    print("  Distribution:", " | ".join(f"{k}: {v}" for k, v in sorted(dist.items())))
    print()


def main() -> None:
    """Entry point: load PDFs → generate test cases → save to JSON."""
    if not OPENROUTER_API_KEY:
        print("ERROR: OPENAI_API_KEY not set in .env")
        sys.exit(1)

    print(f"Loading PDFs from {UPLOADS_DIR} ...")
    raw_texts = _load_pdf_texts()
    documents = _build_langchain_documents(raw_texts)
    print(f"  {len(documents)} pages loaded across {len(list(UPLOADS_DIR.glob('*.pdf')))} PDF(s).\n")

    print("Generating synthetic test cases with Ragas …")
    rows = _generate_testset(documents)

    OUTPUT_PATH.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n✓ Saved {len(rows)} test cases to {OUTPUT_PATH}")

    _print_summary(rows)


if __name__ == "__main__":
    main()
