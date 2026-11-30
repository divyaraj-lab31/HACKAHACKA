from typing import List, Optional, Iterator, Dict, Any, Union, Tuple
from google import genai
from google.genai import types
import logging
import time
from app.services.vector_store import VectorStoreService
from app.utils.time_info import get_time_information
from app.utils.retry import with_retry
from config import (
    GEMINI_API_KEYS,
    GEMINI_MODEL,
    ATLAS_SYSTEM_PROMPT,
    GENERAL_CHAT_ADDENDUM,
)

logger = logging.getLogger("ATLAS")

ALL_APIS_FAILED_MESSAGE = (
    "Gemini API rate limit reached on the free tier (429 Resource Exhausted). "
    "Please wait a few seconds and try again, or add additional Gemini API keys in .env (GEMINI_API_KEY_2, etc.) for automatic key rotation."
)

class AllGeminiApisFailedError(Exception):
    pass

# Compatibility alias
AllGroqApisFailedError = AllGeminiApisFailedError

LANGUAGE_MAP = {
    "en": "English",
    "hi": "Hindi (हिंदी)",
    "mr": "Marathi (मराठी)",
    "es": "Spanish (Español)",
    "fr": "French (Français)",
    "de": "German (Deutsch)",
    "ja": "Japanese (日本語)",
    "zh": "Chinese (中文)",
    "ru": "Russian (Русский)",
    "ar": "Arabic (العربية)",
    "pt": "Portuguese (Português)",
    "it": "Italian (Italiano)",
    "bn": "Bengali (বাংলা)",
    "ta": "Tamil (தமிழ்)",
    "te": "Telugu (తెలుగు)",
    "gu": "Gujarati (ગુજરાતી)",
}

def escape_curly_braces(text: str) -> str:
    if not text:
        return text
    return text.replace("{", "{{").replace("}", "}}")

_REPEAT_WINDOW = 100
_REPEAT_THRESHOLD = 3
_REPEAT_CHECK_INTERVAL = 200

def _detect_repetition_loop(text: str) -> bool:
    if len(text) < _REPEAT_WINDOW * _REPEAT_THRESHOLD:
        return False
    phrase = text[-_REPEAT_WINDOW:]
    return text.count(phrase) >= _REPEAT_THRESHOLD

def _truncate_at_repetition(text: str) -> str:
    if len(text) < _REPEAT_WINDOW * _REPEAT_THRESHOLD:
        return text
    phrase = text[-_REPEAT_WINDOW:]
    if text.count(phrase) < _REPEAT_THRESHOLD:
        return text
    first = text.find(phrase)
    second = text.find(phrase, first + 1)
    if second > first:
        return text[:second].rstrip()
    return text

def _is_rate_limit_error(exc: BaseException) -> bool:
    msg = str(exc).lower()
    return "429" in str(exc) or "rate limit" in msg or "quota" in msg or "resource_exhausted" in msg or "too many requests" in msg

def _log_timing(label: str, elapsed: float, extra: str = ""):
    msg = f"[TIMING] {label}: {elapsed:.3f}s"
    if extra:
        msg += f" ({extra})"
    logger.info(msg)

def _mask_api_key(key: str) -> str:
    if not key or len(key) <= 12:
        return "***masked***"
    return f"{key[:8]}...{key[-4:]}"

class GeminiService:

    def __init__(self, vector_store_service: Optional[VectorStoreService] = None):
        if not GEMINI_API_KEYS:
            raise ValueError(
                "No Gemini API keys configured. Set GEMINI_API_KEY (and optionally GEMINI_API_KEY_2, ...) in .env"
            )

        self.clients = [genai.Client(api_key=key) for key in GEMINI_API_KEYS]
        self.model = GEMINI_MODEL
        self.vector_store = vector_store_service
        logger.info(f"Initialized GeminiService with {len(GEMINI_API_KEYS)} API key(s) on model '{self.model}'")

    def _build_system_and_contents(
        self,
        question: str,
        chat_history: Optional[List[tuple]] = None,
        extra_system_parts: Optional[List[str]] = None,
        mode_addendum: Optional[str] = None,
        skip_retrieval: bool = False,
        language: Optional[str] = "en",
    ) -> Tuple[List[types.Content], types.GenerateContentConfig]:
        context = ""

        if not skip_retrieval and self.vector_store:
            t0 = time.perf_counter()
            try:
                retriever = self.vector_store.get_retriever(k=5)
                context_docs = retriever.invoke(question)
                if context_docs:
                    context = "\n".join([doc.page_content for doc in context_docs])
                    context_sources = [doc.metadata.get("source", "unknown") for doc in context_docs]
                    logger.info("[CONTEXT] Retrieved %d chunks from sources: %s", len(context_docs), context_sources)
                else:
                    logger.info("[CONTEXT] No relevant chunks found for query")
            except Exception as retrieval_err:
                logger.warning("Vector store retrieval failed, using empty context: %s", retrieval_err)
            finally:
                _log_timing("vector_db", time.perf_counter() - t0)

        time_info = get_time_information()
        system_message = ATLAS_SYSTEM_PROMPT
        system_message += f"\n\nCurrent time and date: {time_info}"

        if context:
            system_message += f"\n\nRelevant context from your learning data and past conversations:\n{context}"

        if extra_system_parts:
            system_message += "\n\n" + "\n\n".join(extra_system_parts)

        if mode_addendum:
            system_message += f"\n\n{mode_addendum}"

        if language and language.lower() != "en":
            lang_name = LANGUAGE_MAP.get(language.lower(), language)
            system_message += f"\n\n[LANGUAGE INSTRUCTION]\nYou MUST respond in {lang_name}. Keep your helpful ATLAS persona, concise structure, and conversational tone naturally in {lang_name}."

        contents = []
        if chat_history:
            for human_msg, ai_msg in chat_history:
                if human_msg:
                    contents.append(types.Content(role="user", parts=[types.Part.from_text(text=human_msg)]))
                if ai_msg:
                    contents.append(types.Content(role="model", parts=[types.Part.from_text(text=ai_msg)]))

        contents.append(types.Content(role="user", parts=[types.Part.from_text(text=question)]))

        config = types.GenerateContentConfig(
            system_instruction=system_message,
            temperature=0.7,
            max_output_tokens=1024,
        )

        logger.info("[PROMPT] System message length: %d chars | History pairs: %d | Language: %s | Question: %.100s",
                    len(system_message), len(chat_history) if chat_history else 0, language or 'en', question)

        return contents, config

    def _invoke_llm(
        self,
        contents: list,
        config: types.GenerateContentConfig,
        key_start_index: int = 0,
    ) -> str:
        n = len(self.clients)
        last_exc = None
        keys_tried = []

        for j in range(n):
            i = (key_start_index + j) % n
            keys_tried.append(i)
            masked_key = _mask_api_key(GEMINI_API_KEYS[i])
            logger.info(f"Trying Gemini API key #{i + 1}/{n}: {masked_key}")

            def _invoke():
                client = self.clients[i]
                response = client.models.generate_content(
                    model=self.model,
                    contents=contents,
                    config=config,
                )
                return response.text or ""

            try:
                text = with_retry(_invoke, max_retries=2, initial_delay=0.5)

                if i > 0:
                    logger.info(f"Fallback successful: Gemini API key #{i + 1}/{n} succeeded: {masked_key}")

                if _detect_repetition_loop(text):
                    logger.warning("[INVOKE] Repetition loop detected — truncating response (%d chars)", len(text))
                    text = _truncate_at_repetition(text)

                return text

            except Exception as e:
                last_exc = e
                if _is_rate_limit_error(e):
                    logger.warning(f"Gemini API key #{i + 1}/{n} rate limited: {masked_key}")
                else:
                    logger.warning(f"Gemini API key #{i + 1}/{n} failed: {masked_key} - {str(e)[:100]}")

                if i < n - 1:
                    logger.info("Falling back to next Gemini API key...")
                    continue
                break

        masked_all = ", ".join([_mask_api_key(GEMINI_API_KEYS[j]) for j in keys_tried])
        logger.error(f"All {n} Gemini API key(s) failed. Tried: {masked_all}")
        raise AllGeminiApisFailedError(ALL_APIS_FAILED_MESSAGE) from last_exc

    def _stream_llm(
        self,
        contents: list,
        config: types.GenerateContentConfig,
        key_start_index: int = 0,
    ) -> Iterator[str]:
        n = len(self.clients)
        last_exc = None

        for j in range(n):
            i = (key_start_index + j) % n
            masked_key = _mask_api_key(GEMINI_API_KEYS[i])
            logger.info(f"Streaming with Gemini API key #{i + 1}/{n}: {masked_key}")

            try:
                client = self.clients[i]
                chunk_count = 0
                first_chunk_time = None
                stream_start = time.perf_counter()
                accumulated = ""
                last_check_len = 0
                repetition_stopped = False

                for chunk in client.models.generate_content_stream(
                    model=self.model,
                    contents=contents,
                    config=config,
                ):
                    content = chunk.text or ""
                    if content:
                        if first_chunk_time is None:
                            first_chunk_time = time.perf_counter() - stream_start
                            _log_timing("first_chunk", first_chunk_time)

                        chunk_count += 1
                        accumulated += content

                        if len(accumulated) - last_check_len >= _REPEAT_CHECK_INTERVAL:
                            last_check_len = len(accumulated)
                            if _detect_repetition_loop(accumulated):
                                logger.warning("[STREAM] Repetition loop detected after %d chars — stopping", len(accumulated))
                                repetition_stopped = True
                                break

                        yield content

                total_stream = time.perf_counter() - stream_start
                _log_timing("gemini_stream_total", total_stream, f"chunks: {chunk_count}{', TRUNCATED-REPETITION' if repetition_stopped else ''}")

                if i > 0 and chunk_count > 0:
                    logger.info(f"Fallback successful: Gemini API key #{i + 1}/{n} streamed: {masked_key}")
                return

            except Exception as e:
                last_exc = e
                if _is_rate_limit_error(e):
                    logger.warning(f"Gemini API key #{i + 1}/{n} rate limited: {masked_key}")
                else:
                    logger.warning(f"Gemini API key #{i + 1}/{n} failed: {masked_key} - {str(e)[:100]}")

                if i < n - 1:
                    logger.info("Falling back to next Gemini API key for stream...")
                    continue
                break

        logger.error(f"All {n} Gemini API key(s) failed during stream.")
        raise AllGeminiApisFailedError(ALL_APIS_FAILED_MESSAGE) from last_exc

    def get_response(
        self,
        question: str,
        chat_history: Optional[List[tuple]] = None,
        key_start_index: int = 0,
        language: Optional[str] = "en",
    ) -> str:
        try:
            contents, config = self._build_system_and_contents(
                question, chat_history, mode_addendum=GENERAL_CHAT_ADDENDUM, language=language,
            )
            t0 = time.perf_counter()
            result = self._invoke_llm(contents, config, key_start_index=key_start_index)
            _log_timing("gemini_api", time.perf_counter() - t0)
            logger.info("[RESPONSE] General chat | Length: %d chars | Preview: %.120s", len(result), result)
            return result
        except AllGeminiApisFailedError:
            raise
        except Exception as e:
            raise Exception(f"Error getting response from Gemini: {str(e)}") from e

    def stream_response(
        self,
        question: str,
        chat_history: Optional[List[tuple]] = None,
        key_start_index: int = 0,
        language: Optional[str] = "en",
    ) -> Iterator[Union[str, Dict[str, Any]]]:
        try:
            contents, config = self._build_system_and_contents(
                question, chat_history, mode_addendum=GENERAL_CHAT_ADDENDUM, language=language,
            )
            yield {"_activity": {"event": "context_retrieved", "message": "Retrieved relevant context from knowledge base"}}
            yield from self._stream_llm(contents, config, key_start_index=key_start_index)
        except AllGeminiApisFailedError:
            raise
        except Exception as e:
            raise Exception(f"Error streaming response from Gemini: {str(e)}") from e

# Alias for backward compatibility
GroqService = GeminiService
