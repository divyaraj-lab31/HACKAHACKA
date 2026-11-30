"""
Compatibility module re-exporting GeminiService as GroqService.
"""
from app.services.gemini_service import (
    GeminiService,
    GeminiService as GroqService,
    AllGeminiApisFailedError,
    AllGeminiApisFailedError as AllGroqApisFailedError,
    escape_curly_braces,
)

__all__ = [
    "GeminiService",
    "GroqService",
    "AllGeminiApisFailedError",
    "AllGroqApisFailedError",
    "escape_curly_braces",
]
