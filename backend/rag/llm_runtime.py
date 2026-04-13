import re
import time
from dataclasses import dataclass


@dataclass
class LLMGenerationResult:
    text: str
    elapsed_ms: float
    timed_out: bool = False
    error: Exception | None = None


def generate_llm_answer(
    llm,
    prompt: str,
    *,
    timeout_seconds: float,
) -> LLMGenerationResult:
    started = time.perf_counter()
    answer_parts = []
    timed_out = False
    error = None

    try:
        for chunk in llm.stream(prompt):
            chunk_text = getattr(chunk, "content", None)
            if chunk_text:
                answer_parts.append(str(chunk_text))

            if (time.perf_counter() - started) >= timeout_seconds:
                timed_out = True
                break
    except Exception as exc:
        error = exc

    return LLMGenerationResult(
        text="".join(answer_parts).strip(),
        elapsed_ms=round((time.perf_counter() - started) * 1000, 2),
        timed_out=timed_out,
        error=error,
    )


def stream_text_tokens(text: str, *, target_chunk_size: int = 32):
    if not text:
        return

    tokens = re.findall(r"\S+\s*", str(text))
    if not tokens:
        return

    current_chunk = []
    current_length = 0

    for token in tokens:
        token_length = len(token)
        if current_chunk and current_length + token_length > target_chunk_size:
            yield "".join(current_chunk)
            current_chunk = [token]
            current_length = token_length
            continue

        current_chunk.append(token)
        current_length += token_length

    if current_chunk:
        yield "".join(current_chunk)
