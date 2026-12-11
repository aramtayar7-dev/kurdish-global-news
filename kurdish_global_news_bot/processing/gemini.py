"""
Kurdish Global News Bot — Gemini Model & Client Public Entry Point

Re-exports `GeminiClient`, model constants (`DEFAULT_GEMINI_MODEL`,
`GEMINI_FALLBACK_MODEL`), and error types from `processing.gemini_client`.
"""

from __future__ import annotations

from config import (
    DEFAULT_GEMINI_MODEL,
    GEMINI_FALLBACK_MODEL,
    GEMINI_MODEL,
    GEMINI_SUPPORTED_MODELS,
    resolve_default_gemini_model,
    resolve_gemini_model_name,
)
from processing.gemini_client import (
    GEMINI_API_BASE_URL,
    GeminiAPIError,
    GeminiClient,
    GeminiQuotaExhaustedError,
    resolve_gemini_system_instruction,
)

__all__ = [
    "DEFAULT_GEMINI_MODEL",
    "GEMINI_API_BASE_URL",
    "GEMINI_FALLBACK_MODEL",
    "GEMINI_MODEL",
    "GEMINI_SUPPORTED_MODELS",
    "GeminiAPIError",
    "GeminiClient",
    "GeminiQuotaExhaustedError",
    "resolve_default_gemini_model",
    "resolve_gemini_model_name",
    "resolve_gemini_system_instruction",
]
