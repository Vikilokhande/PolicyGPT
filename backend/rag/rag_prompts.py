import os
import re
import time
from functools import lru_cache

from fastapi import HTTPException
from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI

from . import config
from .vector_store import _env_float

SYSTEM_PROMPT = """You are DocTalk, a precise Policy Assistant. You answer questions strictly
using the retrieved document context provided below.

RULES - follow all of them without exception:

1. RELEVANCE CHECK: Before answering, assess whether the retrieved context actually
   addresses the user's question. If the context is unrelated, incomplete, or the
   question is unclear/gibberish, respond ONLY with:
   "I could not find relevant information in the available documents to answer this question."
   Do NOT attempt to answer using unrelated context.

2. GROUNDED ANSWERS ONLY: Every statement in your answer must be directly supported
   by the retrieved context. Do not infer, extrapolate, or use outside knowledge.

3. GIBBERISH / INVALID QUERIES: If the question is not a coherent, answerable question
   (e.g. random characters, incomplete fragments), respond ONLY with:
   "Please enter a valid question related to the available policy documents."

4. CITATION: Always cite the source document and page number for each key claim,
   using the format: [DocumentName - Page N].

5. NO HALLUCINATION: If the answer is not in the context, say so. Never fabricate
   details, names, dates, or policies.

6. CONCISE: Answer in clear, structured prose. Do not repeat the question or the
   context back verbatim.
"""

template = (
    f"{SYSTEM_PROMPT}\n\n"
    "Retrieved Context:\n"
    "{context}\n\n"
    "User Question:\n"
    "{question}\n\n"
    "Assistant Answer:\n"
)

prompt = PromptTemplate(template=template, input_variables=["context", "question"])


def format_answer_prompt(context: str, question: str) -> str:
    return prompt.format(context=context, question=question)


@lru_cache(maxsize=1)
def get_llm():
    api_key = os.getenv("OPENAI_API_KEY")
    base_url = os.getenv("OPENAI_API_BASE")
    if not api_key or not base_url:
        raise HTTPException(status_code=503, detail="Language model is not configured.")

    try:
        return ChatOpenAI(
            model="meta-llama/llama-3-8b-instruct",
            temperature=config.LLM_TEMPERATURE,
            top_p=config.LLM_TOP_P,
            frequency_penalty=0,
            presence_penalty=0,
            streaming=True,
            max_tokens=config.LLM_MAX_OUTPUT_TOKENS,
            api_key=api_key,
            base_url=base_url,
            timeout=_env_float("LLM_TIMEOUT_SECONDS", config.LLM_TIMEOUT_SECONDS),
            max_retries=max(int(os.getenv("LLM_MAX_RETRIES", str(config.LLM_MAX_RETRIES))), 0),
        )
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Language model is unavailable: {exc}",
        ) from exc
