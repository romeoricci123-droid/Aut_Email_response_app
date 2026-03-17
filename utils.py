from __future__ import annotations

import html
import logging
import re
from dataclasses import dataclass
from email.header import decode_header, make_header
from email.message import Message
from typing import TYPE_CHECKING, Any

import httpx

from models import GeminiConfig

if TYPE_CHECKING:
    from models import EmailMessage


LANGUAGE_KEYWORDS = {
    "fr": {
        "bonjour",
        "merci",
        "cordialement",
        "réunion",
        "demande",
        "pièce",
        "jointe",
        "aujourd'hui",
    },
    "en": {
        "hello",
        "thanks",
        "regards",
        "meeting",
        "request",
        "attached",
        "today",
        "please",
    },
    "de": {
        "hallo",
        "danke",
        "grüße",
        "besprechung",
        "anfrage",
        "heute",
        "bitte",
    },
}


@dataclass
class GeminiResult:
    text: str
    prompt_tokens: int = 0
    output_tokens: int = 0
    source: str = "unknown"


class GeminiTextGenerator:
    def __init__(self, config: GeminiConfig, logger: logging.Logger) -> None:
        self.config = config
        self.logger = logger
        self.total_prompt_tokens = 0
        self.total_output_tokens = 0
        self._sdk_client: Any = None

        try:
            from google import genai

            self._sdk_client = genai.Client(api_key=self.config.api_key)
        except Exception as exc:  # pragma: no cover - depends on runtime env
            self.logger.warning(
                "google-genai SDK unavailable, using HTTP fallback only: %s",
                exc,
            )

    def generate(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> GeminiResult:
        generation_temperature = self.config.temperature if temperature is None else temperature
        generation_max_tokens = self.config.max_tokens if max_tokens is None else max_tokens

        if self._sdk_client is not None:
            try:
                config: dict[str, Any] = {
                    "temperature": generation_temperature,
                    "max_output_tokens": generation_max_tokens,
                }
                if system_prompt:
                    config["system_instruction"] = system_prompt

                response = self._sdk_client.models.generate_content(
                    model=self.config.model,
                    contents=[{"role": "user", "parts": [{"text": prompt}]}],
                    config=config,
                )

                text = (getattr(response, "text", None) or "").strip()
                if not text:
                    text = self._extract_sdk_text(response)

                prompt_tokens, output_tokens = self._extract_sdk_usage(response)
                self._update_usage(prompt_tokens, output_tokens)

                return GeminiResult(
                    text=text,
                    prompt_tokens=prompt_tokens,
                    output_tokens=output_tokens,
                    source="sdk",
                )
            except Exception as exc:
                self.logger.warning(
                    "Gemini SDK call failed, trying HTTP fallback: %s",
                    exc,
                )

        return self._generate_httpx(
            prompt,
            system_prompt=system_prompt,
            temperature=generation_temperature,
            max_tokens=generation_max_tokens,
        )

    def _generate_httpx(
        self,
        prompt: str,
        *,
        system_prompt: str | None,
        temperature: float,
        max_tokens: int,
    ) -> GeminiResult:
        payload: dict[str, Any] = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": temperature,
                "maxOutputTokens": max_tokens,
            },
        }
        if system_prompt:
            payload["systemInstruction"] = {"parts": [{"text": system_prompt}]}

        response = httpx.post(
            f"https://generativelanguage.googleapis.com/v1beta/models/{self.config.model}:generateContent",
            headers={"Content-Type": "application/json"},
            params={"key": self.config.api_key},
            json=payload,
            timeout=60.0,
        )
        response.raise_for_status()
        data = response.json()

        text = self._extract_rest_text(data)
        usage = data.get("usageMetadata", {})
        prompt_tokens = int(usage.get("promptTokenCount", 0) or 0)
        output_tokens = int(usage.get("candidatesTokenCount", 0) or 0)
        self._update_usage(prompt_tokens, output_tokens)

        return GeminiResult(
            text=text,
            prompt_tokens=prompt_tokens,
            output_tokens=output_tokens,
            source="httpx",
        )

    def _update_usage(self, prompt_tokens: int, output_tokens: int) -> None:
        self.total_prompt_tokens += prompt_tokens
        self.total_output_tokens += output_tokens

    @staticmethod
    def _extract_sdk_usage(response: Any) -> tuple[int, int]:
        usage = getattr(response, "usage_metadata", None)
        if usage is None:
            return 0, 0

        prompt_tokens = int(
            getattr(usage, "prompt_token_count", 0)
            or getattr(usage, "input_token_count", 0)
            or 0
        )
        output_tokens = int(
            getattr(usage, "candidates_token_count", 0)
            or getattr(usage, "output_token_count", 0)
            or 0
        )
        return prompt_tokens, output_tokens

    @staticmethod
    def _extract_sdk_text(response: Any) -> str:
        candidates = getattr(response, "candidates", None) or []
        for candidate in candidates:
            content = getattr(candidate, "content", None)
            if content is None:
                continue
            parts = getattr(content, "parts", None) or []
            texts = [getattr(part, "text", "") for part in parts if getattr(part, "text", "")]
            if texts:
                return "\n".join(texts).strip()
        return ""

    @staticmethod
    def _extract_rest_text(data: dict[str, Any]) -> str:
        candidates = data.get("candidates", [])
        for candidate in candidates:
            content = candidate.get("content", {})
            parts = content.get("parts", [])
            texts = [str(part.get("text", "")) for part in parts if part.get("text")]
            if texts:
                return "\n".join(texts).strip()
        return ""


def decode_mime_header(value: str | None) -> str:
    if not value:
        return ""
    try:
        return str(make_header(decode_header(value)))
    except Exception:
        return value


def html_to_text(html_body: str) -> str:
    without_scripts = re.sub(
        r"<\s*(script|style)[^>]*>.*?<\s*/\s*\1>",
        " ",
        html_body,
        flags=re.IGNORECASE | re.DOTALL,
    )
    without_tags = re.sub(r"<[^>]+>", " ", without_scripts)
    unescaped = html.unescape(without_tags)
    normalized = re.sub(r"\s+", " ", unescaped)
    return normalized.strip()


def extract_text_body(message: Message) -> str:
    if message.is_multipart():
        text_parts: list[str] = []
        html_parts: list[str] = []
        for part in message.walk():
            content_disposition = (part.get("Content-Disposition", "") or "").lower()
            if "attachment" in content_disposition:
                continue

            content_type = (part.get_content_type() or "").lower()
            payload = part.get_payload(decode=True)
            if payload is None:
                continue

            charset = part.get_content_charset() or "utf-8"
            decoded = payload.decode(charset, errors="replace")

            if content_type == "text/plain":
                text_parts.append(decoded)
            elif content_type == "text/html":
                html_parts.append(decoded)

        if text_parts:
            return "\n".join(text_parts).strip()
        if html_parts:
            return html_to_text("\n".join(html_parts)).strip()
        return ""

    payload = message.get_payload(decode=True)
    if payload is None:
        raw = message.get_payload()
        return str(raw).strip() if raw else ""

    charset = message.get_content_charset() or "utf-8"
    decoded = payload.decode(charset, errors="replace")
    if (message.get_content_type() or "").lower() == "text/html":
        return html_to_text(decoded)
    return decoded.strip()


def should_skip_sender(sender_email: str, patterns: list[str]) -> bool:
    sender = sender_email.lower()
    return any(pattern.lower() in sender for pattern in patterns)


def should_skip_subject(subject: str, patterns: list[str]) -> bool:
    lowered = subject.lower()
    return any(pattern.lower() in lowered for pattern in patterns)


def is_bulk_or_automated(headers: dict[str, str]) -> bool:
    lowered = {key.lower(): value.lower() for key, value in headers.items()}

    list_unsubscribe = lowered.get("list-unsubscribe", "")
    precedence = lowered.get("precedence", "")
    auto_submitted = lowered.get("auto-submitted", "")
    x_auto = lowered.get("x-auto-response-suppress", "")

    if list_unsubscribe:
        return True
    if any(token in precedence for token in ("bulk", "junk", "list", "auto_reply")):
        return True
    if any(token in auto_submitted for token in ("auto-generated", "auto-replied")):
        return True
    if any(token in x_auto for token in ("all", "auto")):
        return True

    return False


def detect_language(text: str) -> str:
    tokens = re.findall(r"[a-zA-ZÀ-ÿ']+", text.lower())
    if not tokens:
        return "unknown"

    scores: dict[str, int] = {"fr": 0, "en": 0, "de": 0}
    for token in tokens:
        for language, keywords in LANGUAGE_KEYWORDS.items():
            if token in keywords:
                scores[language] += 1

    best_language = max(scores, key=scores.get)
    if scores[best_language] == 0:
        return "unknown"
    return best_language


def language_label(language_code: str) -> str:
    return {
        "fr": "French",
        "en": "English",
        "de": "German",
    }.get(language_code, "Unknown")


def build_reply_subject(subject: str) -> str:
    clean = subject.strip() or "(no subject)"
    if clean.lower().startswith("re:"):
        return clean
    return f"RE: {clean}"


def combine_references(references: str, message_id: str) -> str:
    refs = references.strip()
    msg_id = message_id.strip()
    if refs and msg_id:
        if msg_id in refs:
            return refs
        return f"{refs} {msg_id}".strip()
    return refs or msg_id


def build_quoted_original(email_message: EmailMessage) -> str:
    sent_at = email_message.received_at.strftime("%Y-%m-%d %H:%M")
    return (
        "On "
        f"{sent_at}, {email_message.from_name or email_message.from_email} wrote:\n"
        + "\n".join(f"> {line}" for line in email_message.body_text.splitlines())
    )
