from __future__ import annotations

import logging
import os
import shutil
import tempfile
import threading
from pathlib import Path

from fastapi import HTTPException

logger = logging.getLogger(__name__)

try:
    import whisper
except ImportError:  # pragma: no cover - depends on runtime dependency installation.
    whisper = None

try:
    import imageio_ffmpeg
except ImportError:  # pragma: no cover - depends on runtime dependency installation.
    imageio_ffmpeg = None

_MODEL_LOCK = threading.Lock()
_WHISPER_MODEL = None
_WHISPER_LOAD_ERROR = ""
_FFMPEG_BOOTSTRAPPED = False
_WHISPER_CACHE_DIR = Path(__file__).resolve().parents[2] / "backend" / "temp" / "whisper-cache"


def _ensure_ffmpeg_on_path() -> str:
    global _FFMPEG_BOOTSTRAPPED

    ffmpeg_path = shutil.which("ffmpeg")
    if ffmpeg_path:
        return ffmpeg_path

    if imageio_ffmpeg is None:
        return ""

    try:
        bundled_exe = Path(imageio_ffmpeg.get_ffmpeg_exe())
    except Exception:
        logger.exception("Unable to resolve bundled ffmpeg executable")
        return ""

    if not bundled_exe.exists():
        return ""

    bootstrap_dir = Path(tempfile.gettempdir()) / "policy_app_voice_ffmpeg"
    bootstrap_dir.mkdir(parents=True, exist_ok=True)
    shim_path = bootstrap_dir / "ffmpeg.exe"

    if not shim_path.exists():
        shutil.copyfile(bundled_exe, shim_path)

    current_path = os.environ.get("PATH", "")
    bootstrap_str = str(bootstrap_dir)
    current_parts = [part.lower() for part in current_path.split(os.pathsep) if part]
    if bootstrap_str.lower() not in current_parts:
        os.environ["PATH"] = f"{bootstrap_str}{os.pathsep}{current_path}" if current_path else bootstrap_str

    _FFMPEG_BOOTSTRAPPED = True
    return str(shim_path)


def _voice_runtime_error() -> str:
    if whisper is None:
        return "Voice transcription is unavailable. Install openai-whisper on the backend."

    if not _ensure_ffmpeg_on_path():
        return "Voice transcription is unavailable. Install ffmpeg and ensure it is available on PATH."

    return ""


def load_whisper():
    global _WHISPER_MODEL
    global _WHISPER_LOAD_ERROR

    if _WHISPER_MODEL is not None:
        return _WHISPER_MODEL

    runtime_error = _voice_runtime_error()
    if runtime_error:
        _WHISPER_LOAD_ERROR = runtime_error
        logger.warning(runtime_error)
        return None

    model_name = str(os.getenv("WHISPER_MODEL", "base") or "base").strip() or "base"
    _WHISPER_CACHE_DIR.mkdir(parents=True, exist_ok=True)

    with _MODEL_LOCK:
        if _WHISPER_MODEL is None:
            try:
                _WHISPER_MODEL = whisper.load_model(
                    model_name,
                    download_root=str(_WHISPER_CACHE_DIR),
                )
                _WHISPER_LOAD_ERROR = ""
            except Exception as exc:
                _WHISPER_LOAD_ERROR = f"Voice transcription is unavailable. Whisper model failed to load: {exc}"
                logger.exception("Unable to load Whisper model '%s'", model_name)
                return None

    return _WHISPER_MODEL


def _require_whisper_model():
    model = load_whisper()
    if model is None:
        raise HTTPException(
            status_code=503,
            detail=_WHISPER_LOAD_ERROR or "Voice transcription is unavailable.",
        )
    return model


def transcribe_audio(file_path: str) -> str:
    try:
        model = _require_whisper_model()
        result = model.transcribe(file_path, fp16=False)
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Whisper transcription failed for %s", file_path)
        detail = "Transcription failed"
        if isinstance(exc, FileNotFoundError) or isinstance(getattr(exc, "__cause__", None), FileNotFoundError):
            detail = "Voice transcription is unavailable. Install ffmpeg and ensure it is available on PATH."
        raise HTTPException(status_code=502, detail=detail) from exc

    transcript = " ".join(str((result or {}).get("text") or "").split()).strip()
    if not transcript:
        raise HTTPException(status_code=400, detail="No speech detected")
    return transcript
