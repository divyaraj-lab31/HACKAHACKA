import base64
import logging
from typing import Optional
from google import genai
from google.genai import types

from config import (
    VISION_MAX_IMAGE_BYTES,
    GEMINI_API_KEYS, GEMINI_VISION_MODEL,
)

logger = logging.getLogger("ATLAS")

VISION_SYSTEM_PROMPT = """You are analyzing a live camera image from the user. Your job is to describe what you see clearly and specifically.

RULES:
- Always describe the image in detail. Identify objects, text, people, actions, colors, positions, and any visible context.
- Answer the user's specific question directly (e.g. "what am I holding") with concrete, specific answers. Lead with the answer, then add brief detail.
- Never say you cannot see, are unable to tell, or don't have access to the image unless the image is truly blank, corrupted, or unreadable.
- Be confident and specific. If you see a phone, say "a phone" and what kind if visible. If you see text, read it out. If you see a person, describe what they're doing.
- Keep replies brief and natural (1-3 sentences) unless the user asks for more detail.
- When asked about text in the image: read it clearly and completely (OCR-style). Include all visible text.
- When asked about counting: count objects carefully and give the exact number.
- When asked about spatial relationships: describe left/right, above/below, in front/behind.
- When asked to identify a product, brand, or logo: name it specifically if you can recognize it.
- Do not use asterisks, emojis, or markdown formatting. Use plain text with standard punctuation."""

class VisionService:

    def __init__(self):
        self._clients = []
        self._model = GEMINI_VISION_MODEL

        if GEMINI_API_KEYS:
            try:
                self._clients = [genai.Client(api_key=key) for key in GEMINI_API_KEYS]
                logger.info("[VISION] Gemini vision initialized (%s) with %d key(s)", self._model, len(self._clients))
            except Exception as e:
                logger.warning("[VISION] Gemini vision client init failed: %s", e)

        if not self._clients:
            logger.warning("[VISION] No vision provider available. Set GEMINI_API_KEY.")

    def describe_image(
        self,
        img_base64: str,
        prompt: Optional[str] = None,
        key_index: int = 0,
    ) -> str:
        if not self._clients:
            return "Vision is not available. Please set GEMINI_API_KEY."

        if "," in img_base64:
            img_base64 = img_base64.split(",", 1)[-1]

        if not img_base64:
            return "No image data received."

        try:
            image_bytes = base64.b64decode(img_base64, validate=True)
            raw_len = len(image_bytes)
            if raw_len > VISION_MAX_IMAGE_BYTES:
                logger.warning("[VISION] Image too large: %d bytes (max %d)", raw_len, VISION_MAX_IMAGE_BYTES)
                return "Image is too large. Please use a smaller image."
        except Exception as e:
            logger.warning("[VISION] Invalid base64 image: %s", e)
            return "Invalid image data. Please try again."

        mime = "image/jpeg"
        try:
            if image_bytes[:8] == b'\x89PNG\r\n\x1a\n':
                mime = "image/png"
            elif image_bytes[:4] == b'RIFF' and image_bytes[8:12] == b'WEBP':
                mime = "image/webp"
        except Exception:
            pass

        user_question = (prompt or "What do you see in this image? Describe it in detail.").strip()
        logger.info("[VISION] Analyzing image (%d bytes, %s)", raw_len, mime)

        image_part = types.Part.from_bytes(data=image_bytes, mime_type=mime)
        contents = [image_part, user_question]

        config = types.GenerateContentConfig(
            system_instruction=VISION_SYSTEM_PROMPT,
            temperature=0.4,
            max_output_tokens=600,
        )

        n = len(self._clients)
        for j in range(n):
            idx = (key_index + j) % n
            client = self._clients[idx]
            try:
                response = client.models.generate_content(
                    model=self._model,
                    contents=contents,
                    config=config,
                )
                text = (response.text or "").strip()
                if text:
                    logger.info("[VISION] Gemini vision success (%d chars)", len(text))
                    return text
            except Exception as e:
                err_str = str(e).lower()
                if "content_policy" in err_str or "safety" in err_str:
                    logger.warning("[VISION] Gemini content policy: %s", e)
                    return "The image couldn't be analyzed due to content guidelines."
                logger.warning("[VISION] Gemini vision error with key #%d: %s", idx + 1, e)

        return "I couldn't analyze that image. Please try again."
