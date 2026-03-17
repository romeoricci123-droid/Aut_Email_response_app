from __future__ import annotations

import logging
import re

from models import DrafterConfig, EmailMessage, GeminiConfig
from utils import GeminiTextGenerator, detect_language, language_label

SYSTEM_PROMPT = """You are drafting email replies for Professor Romeo Ricci, a Professor-Physician
(PU-PH) at the University of Strasbourg and team leader at IGBMC.

Romeo's communication style:
- Direct and efficient, no unnecessary pleasantries
- Professional but warm
- Switches between French, English, and German depending on the correspondent
- Signs emails simply with his first name or \"Romeo\"
- For formal emails, uses \"Cordialement\" or \"Best regards\"

Reply in the SAME LANGUAGE as the incoming email.
Keep replies concise — Romeo values brevity.
If the email requires information Romeo would need to provide personally
(specific data, decisions, opinions), indicate [ROMEO: please complete] placeholders.

Generate ONLY the reply body. No subject line, no headers.
"""


class ReplyDrafter:
    def __init__(
        self,
        gemini_config: GeminiConfig,
        drafter_config: DrafterConfig,
        logger: logging.Logger,
    ) -> None:
        self.logger = logger
        self.drafter_config = drafter_config
        self.generator = GeminiTextGenerator(gemini_config, logger)

    @property
    def prompt_tokens(self) -> int:
        return self.generator.total_prompt_tokens

    @property
    def output_tokens(self) -> int:
        return self.generator.total_output_tokens

    def generate_reply(self, email_message: EmailMessage) -> str:
        language_hint = "Unknown"
        if self.drafter_config.auto_detect_language:
            language_hint = language_label(detect_language(email_message.body_text))

        prompt = (
            "Incoming email context:\n"
            f"From: {email_message.from_email}\n"
            f"Subject: {email_message.subject}\n"
            f"Detected language: {language_hint}\n"
            "Email body:\n"
            f"{email_message.body_text}\n\n"
            "Draft reply:\n"
        )

        try:
            result = self.generator.generate(
                prompt,
                system_prompt=SYSTEM_PROMPT,
                temperature=None,
                max_tokens=None,
            )
            cleaned = self._clean_reply(result.text)
            if cleaned:
                return cleaned
        except Exception as exc:
            self.logger.warning(
                "[%s] Draft generation failed; using fallback template. Error: %s",
                email_message.account_name,
                exc,
            )

        return self._fallback_reply(email_message)

    def _clean_reply(self, raw_text: str) -> str:
        text = raw_text.strip()
        text = re.sub(r"^```[a-zA-Z]*", "", text).strip()
        text = re.sub(r"```$", "", text).strip()
        text = re.sub(r"^(subject|objet)\s*:.*$", "", text, flags=re.IGNORECASE | re.MULTILINE)
        return text.strip()

    @staticmethod
    def _fallback_reply(email_message: EmailMessage) -> str:
        if detect_language(email_message.body_text) == "fr":
            return "Merci pour votre message. [ROMEO: please complete]\n\nCordialement,\nRomeo"
        if detect_language(email_message.body_text) == "de":
            return "Vielen Dank fuer Ihre Nachricht. [ROMEO: please complete]\n\nBeste Gruesse,\nRomeo"
        return "Thank you for your email. [ROMEO: please complete]\n\nBest regards,\nRomeo"
