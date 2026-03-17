from __future__ import annotations

import logging
from abc import ABC, abstractmethod

from models import EmailMessage


class EmailAccount(ABC):
    def __init__(self, config: object, logger: logging.Logger) -> None:
        self.config = config
        self.logger = logger

    @abstractmethod
    def connect(self) -> None:
        """Establish a read-only connection to inbox + draft store."""

    @abstractmethod
    def fetch_unread_emails(self, lookback_hours: int) -> list[EmailMessage]:
        """Fetch unread inbox emails within the requested lookback window."""

    @abstractmethod
    def draft_exists(self, original_email: EmailMessage) -> bool:
        """Return True if a reply draft already exists for this email."""

    @abstractmethod
    def create_draft(self, original_email: EmailMessage, draft_body: str) -> None:
        """Create a draft reply. Must never send emails."""

    @abstractmethod
    def disconnect(self) -> None:
        """Close network connections safely."""
