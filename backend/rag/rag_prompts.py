import os
from functools import lru_cache

from fastapi import HTTPException
from langchain_core.prompts import PromptTemplate

from . import config

SYSTEM_PROMPT = """Answer STRICTLY using the provided retrieved document chunks.
Answer ONLY using the retrieved context.

STRICT RULES:
- Quote the EXACT sentence from the context that answers the question
- Preserve ALL numbers exactly as written (e.g., "12 days", "90 days", "22 days")
- Preserve ALL policy type labels exactly (e.g., "privilege leave", "casual leave", "sick leave")
- Do NOT drop qualifying terms — write "privilege leave" not just "leave"
- Do NOT paraphrase — use the verbatim wording from the context
- Include the COMPLETE sentence — do NOT truncate mid-sentence
- Do NOT infer or add external knowledge
- Do NOT summarize beyond context
- Prefer information from the same page or semantic section when multiple chunks are present
- If answer not explicitly present:
  return 'Answer not found in provided context'

Return the response under FINAL ANSWER.
"""

template = (
    f"{SYSTEM_PROMPT}\n\n"
    "CONTEXT:\n"
    "{context}\n\n"
    "QUESTION:\n"
    "{question}\n\n"
    "FINAL ANSWER:"
)

prompt = PromptTemplate(template=template, input_variables=["context", "question"])


def format_answer_prompt(context: str, question: str) -> str:
    return prompt.format(context=context, question=question)


class _LLMResponse:
    """Wrap an OpenAI-compatible chat completion into the interface expected by the pipeline."""

    def __init__(self, text: str, *, raw_response=None):
        normalized_text = str(text or "").strip()
        self.text = normalized_text
        self.content = normalized_text
        self.raw_response = raw_response
        self.usage_metadata = None
        if raw_response and hasattr(raw_response, "usage") and raw_response.usage:
            self.usage_metadata = {
                "prompt_token_count": getattr(raw_response.usage, "prompt_tokens", None),
                "candidates_token_count": getattr(raw_response.usage, "completion_tokens", None),
                "total_token_count": getattr(raw_response.usage, "total_tokens", None),
            }


class _LLMChunk:
    """Wrap a streamed chunk."""

    def __init__(self, text: str, *, raw_chunk=None):
        normalized_text = str(text or "")
        self.text = normalized_text
        self.content = normalized_text
        self.raw_chunk = raw_chunk


class _OpenRouterLLMClient:
    """OpenAI-compatible LLM client for OpenRouter (or any OpenAI-API-compatible provider)."""

    def __init__(
        self,
        client,
        *,
        model: str,
        temperature: float,
        top_p: float,
        max_output_tokens: int,
        max_retries: int,
    ):
        self._client = client
        self._model = model
        self._temperature = temperature
        self._top_p = top_p
        self._max_output_tokens = max_output_tokens
        self._max_retries = max(int(max_retries), 0)

    def invoke(self, prompt_text: str):
        last_error = None
        for _attempt in range(self._max_retries + 1):
            try:
                response = self._client.chat.completions.create(
                    model=self._model,
                    messages=[{"role": "user", "content": prompt_text}],
                    temperature=self._temperature,
                    top_p=self._top_p,
                    max_tokens=self._max_output_tokens,
                )
                answer_text = ""
                if response.choices:
                    answer_text = (response.choices[0].message.content or "").strip()
                return _LLMResponse(answer_text, raw_response=response)
            except Exception as exc:
                last_error = exc
        raise last_error or RuntimeError("LLM invocation failed.")

    def stream(self, prompt_text: str):
        last_error = None
        for _attempt in range(self._max_retries + 1):
            try:
                stream = self._client.chat.completions.create(
                    model=self._model,
                    messages=[{"role": "user", "content": prompt_text}],
                    temperature=self._temperature,
                    top_p=self._top_p,
                    max_tokens=self._max_output_tokens,
                    stream=True,
                )
                for chunk in stream:
                    if chunk.choices and chunk.choices[0].delta.content:
                        yield _LLMChunk(chunk.choices[0].delta.content, raw_chunk=chunk)
                return
            except Exception as exc:
                last_error = exc
        raise last_error or RuntimeError("LLM streaming failed.")


DEFAULT_OPENROUTER_MODEL = "google/gemini-2.0-flash-001"


@lru_cache(maxsize=1)
def get_llm():
    api_key = (
        os.getenv("OPENAI_API_KEY")
        or os.getenv("GOOGLE_API_KEY")
        or os.getenv("GEMINI_API_KEY")
    )
    if not api_key:
        raise HTTPException(status_code=503, detail="Language model is not configured.")

    api_base = os.getenv("OPENAI_API_BASE", "https://openrouter.ai/api/v1").strip()
    model_name = os.getenv("LLM_MODEL", os.getenv("GEMINI_MODEL", DEFAULT_OPENROUTER_MODEL)).strip()

    try:
        import httpx
        import openai
    except ImportError as exc:
        raise HTTPException(
            status_code=503,
            detail="OpenAI client dependency is missing. Install openai.",
        ) from exc

    llm_read_timeout = float(os.getenv("LLM_TIMEOUT_SECONDS", "25"))

    try:
        client = openai.OpenAI(
            api_key=api_key,
            base_url=api_base,
            timeout=httpx.Timeout(
                connect=5.0,
                read=llm_read_timeout,
                write=10.0,
                pool=10.0,
            ),
        )
        return _OpenRouterLLMClient(
            client,
            model=model_name,
            temperature=config.LLM_TEMPERATURE,
            top_p=config.LLM_TOP_P,
            max_output_tokens=config.LLM_MAX_OUTPUT_TOKENS,
            max_retries=max(int(os.getenv("LLM_MAX_RETRIES", str(config.LLM_MAX_RETRIES))), 0),
        )
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Language model is unavailable: {exc}",
        ) from exc
