from __future__ import annotations

import os
import re
from datetime import datetime
from pathlib import Path
from typing import Annotated, Any, Literal, Union

import yaml
from pydantic import BaseModel, Field, ValidationError

ENV_REF_RE = re.compile(r"<from_env:\s*([A-Z0-9_]+)\s*>")


class BaseAccountConfig(BaseModel):
    name: str
    email: str
    protocol: Literal["ews", "imap"]


class EWSAccountConfig(BaseAccountConfig):
    protocol: Literal["ews"] = "ews"
    server: str
    username: str
    password: str
    domain: str | None = None


class IMAPAccountConfig(BaseAccountConfig):
    protocol: Literal["imap"] = "imap"
    imap_server: str
    imap_port: int = 993
    smtp_server: str
    smtp_port: int = 587
    password: str


AccountConfig = Annotated[
    Union[EWSAccountConfig, IMAPAccountConfig],
    Field(discriminator="protocol"),
]


class GeminiConfig(BaseModel):
    api_key: str
    model: str = "gemini-3-flash"
    temperature: float = 0.7
    max_tokens: int = 1024


class DrafterConfig(BaseModel):
    lookback_hours: int = 24
    skip_senders: list[str] = Field(default_factory=list)
    skip_subjects: list[str] = Field(default_factory=list)
    skip_if_draft_exists: bool = True
    auto_detect_language: bool = True
    request_delay_seconds: float = 0.5


class LoggingConfig(BaseModel):
    level: str = "INFO"
    file: str = "/var/log/email-drafter.log"


class AppConfig(BaseModel):
    accounts: list[AccountConfig]
    gemini: GeminiConfig
    drafter: DrafterConfig
    logging: LoggingConfig


class EmailMessage(BaseModel):
    account_name: str
    account_email: str
    account_protocol: Literal["ews", "imap"]
    provider_message_id: str
    message_id: str
    subject: str
    from_email: str
    from_name: str = ""
    to_emails: list[str] = Field(default_factory=list)
    cc_emails: list[str] = Field(default_factory=list)
    received_at: datetime
    body_text: str
    headers: dict[str, str] = Field(default_factory=dict)
    references: str = ""
    in_reply_to: str = ""
    is_calendar_invite: bool = False

    def preview(self, limit: int = 500) -> str:
        compact = " ".join(self.body_text.split())
        return compact[:limit]


class DraftMessage(BaseModel):
    to_email: str
    cc_emails: list[str] = Field(default_factory=list)
    subject: str
    body_text: str
    in_reply_to: str = ""
    references: str = ""


def _resolve_env_refs(value: Any) -> Any:
    if isinstance(value, str):
        match = ENV_REF_RE.fullmatch(value.strip())
        if not match:
            return value
        env_var = match.group(1)
        resolved = os.getenv(env_var)
        if resolved is None:
            raise ValueError(f"Environment variable '{env_var}' is required but not set")
        return resolved

    if isinstance(value, list):
        return [_resolve_env_refs(item) for item in value]

    if isinstance(value, dict):
        return {key: _resolve_env_refs(item) for key, item in value.items()}

    return value


def load_config(path: str | Path) -> AppConfig:
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as handle:
        raw_config = yaml.safe_load(handle) or {}

    resolved_config = _resolve_env_refs(raw_config)
    try:
        return AppConfig.model_validate(resolved_config)
    except ValidationError as exc:
        raise ValueError(f"Invalid configuration: {exc}") from exc
