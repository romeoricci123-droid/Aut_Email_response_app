from __future__ import annotations

import argparse
import logging
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

from accounts import EWSAccount, IMAPAccount
from classifier import ClassificationLabel, EmailClassifier
from drafter import ReplyDrafter
from models import AppConfig, EWSAccountConfig, EmailMessage, IMAPAccountConfig, load_config
from utils import build_reply_subject, is_bulk_or_automated, should_skip_sender, should_skip_subject


def setup_logging(config: AppConfig) -> logging.Logger:
    log_level = getattr(logging, config.logging.level.upper(), logging.INFO)

    root_logger = logging.getLogger()
    root_logger.handlers.clear()
    root_logger.setLevel(log_level)

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        "%Y-%m-%d %H:%M:%S",
    )

    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    root_logger.addHandler(stream_handler)

    if config.logging.file:
        try:
            file_handler = logging.FileHandler(config.logging.file)
            file_handler.setFormatter(formatter)
            root_logger.addHandler(file_handler)
        except OSError as exc:
            root_logger.warning(
                "Could not open log file '%s': %s. Continuing with stdout logging only.",
                config.logging.file,
                exc,
            )

    logger = logging.getLogger("email_autodrafter")
    logger.setLevel(log_level)
    return logger


def create_account(account_config: EWSAccountConfig | IMAPAccountConfig, logger: logging.Logger) -> Any:
    if isinstance(account_config, EWSAccountConfig):
        return EWSAccount(account_config, logger)
    if isinstance(account_config, IMAPAccountConfig):
        return IMAPAccount(account_config, logger)
    raise TypeError(f"Unsupported account config type: {type(account_config)}")


class EmailAutoDrafter:
    def __init__(self, config: AppConfig, logger: logging.Logger) -> None:
        self.config = config
        self.logger = logger
        self.classifier = EmailClassifier(config.gemini, logger)
        self.drafter = ReplyDrafter(config.gemini, config.drafter, logger)
        self._self_addresses = {account.email.lower() for account in config.accounts}

    def run(self) -> None:
        start_time = datetime.now()
        total_processed = 0
        summaries: list[dict[str, Any]] = []
        created_drafts: list[tuple[str, str, str]] = []

        for account_config in self.config.accounts:
            account_summary = {
                "name": account_config.name,
                "processed": 0,
                "drafts": 0,
                "skipped": defaultdict(int),
                "errors": 0,
            }
            account = create_account(account_config, self.logger)

            try:
                account.connect()
                unread_emails = account.fetch_unread_emails(self.config.drafter.lookback_hours)
                self.logger.info(
                    "[%s] Unread candidate emails in lookback window: %d",
                    account_config.name,
                    len(unread_emails),
                )

                for email_message in unread_emails:
                    total_processed += 1
                    account_summary["processed"] += 1

                    skip_reason = self._pre_filter_skip_reason(email_message)
                    if skip_reason:
                        account_summary["skipped"][skip_reason] += 1
                        self.logger.info(
                            "[%s] Skipped (%s): from=%s | subject=%s",
                            account_config.name,
                            skip_reason,
                            email_message.from_email,
                            build_reply_subject(email_message.subject),
                        )
                        continue

                    if self.config.drafter.skip_if_draft_exists:
                        try:
                            if account.draft_exists(email_message):
                                account_summary["skipped"]["draft_exists"] += 1
                                self.logger.info(
                                    "[%s] Skipped (draft_exists): from=%s | subject=%s",
                                    account_config.name,
                                    email_message.from_email,
                                    build_reply_subject(email_message.subject),
                                )
                                continue
                        except Exception as exc:
                            self.logger.warning(
                                "[%s] Failed checking draft existence; continuing: %s",
                                account_config.name,
                                exc,
                            )

                    classification = self.classifier.classify(email_message)
                    if classification != ClassificationLabel.NEEDS_REPLY:
                        skip_key = "fyi" if classification == ClassificationLabel.FYI_ONLY else "classifier_skip"
                        account_summary["skipped"][skip_key] += 1
                        self.logger.info(
                            "[%s] Skipped (%s): from=%s | subject=%s",
                            account_config.name,
                            classification.value,
                            email_message.from_email,
                            build_reply_subject(email_message.subject),
                        )
                        continue

                    draft_body = self.drafter.generate_reply(email_message)
                    account.create_draft(email_message, draft_body)
                    account_summary["drafts"] += 1
                    created_drafts.append(
                        (
                            account_config.name,
                            build_reply_subject(email_message.subject),
                            email_message.from_name or email_message.from_email,
                        )
                    )
                    self.logger.info(
                        "[%s] Draft created: from=%s | subject=%s",
                        account_config.name,
                        email_message.from_email,
                        email_message.subject,
                    )

                    delay = max(0.0, self.config.drafter.request_delay_seconds)
                    if delay > 0:
                        time.sleep(delay)

            except Exception:
                account_summary["errors"] += 1
                self.logger.exception(
                    "[%s] Account processing failed. Continuing with next account.",
                    account_config.name,
                )
            finally:
                try:
                    account.disconnect()
                except Exception:
                    self.logger.exception("[%s] Failed to disconnect account cleanly", account_config.name)

            summaries.append(account_summary)

        self._log_summary(start_time, total_processed, summaries, created_drafts)

    def _pre_filter_skip_reason(self, email_message: EmailMessage) -> str | None:
        sender = email_message.from_email.lower().strip()
        if sender in self._self_addresses:
            return "self_sent"

        if should_skip_sender(sender, self.config.drafter.skip_senders):
            return "skip_sender"

        if should_skip_subject(email_message.subject, self.config.drafter.skip_subjects):
            return "skip_subject"

        if is_bulk_or_automated(email_message.headers):
            return "bulk_or_automated"

        if email_message.is_calendar_invite:
            return "calendar_invite"

        if not email_message.body_text.strip():
            return "empty_body"

        return None

    def _log_summary(
        self,
        start_time: datetime,
        total_processed: int,
        summaries: list[dict[str, Any]],
        created_drafts: list[tuple[str, str, str]],
    ) -> None:
        timestamp = start_time.strftime("%Y-%m-%d %H:%M")
        lines: list[str] = [f"Email Auto-Drafter Summary — {timestamp}", "━" * 50]
        lines.append(f"Processed: {total_processed} emails across {len(summaries)} accounts")

        for summary in summaries:
            skipped_total = sum(summary["skipped"].values())
            lines.append(
                f"  {summary['name']}: {summary['processed']} emails -> "
                f"{summary['drafts']} drafts, {skipped_total} skipped"
            )

        lines.append("")
        lines.append("Drafts created:")
        if created_drafts:
            for index, (account_name, subject, sender) in enumerate(created_drafts, start=1):
                lines.append(f"  {index}. [{account_name}] {subject} — from {sender}")
        else:
            lines.append("  (none)")

        input_tokens = self.classifier.prompt_tokens + self.drafter.prompt_tokens
        output_tokens = self.classifier.output_tokens + self.drafter.output_tokens
        estimated_cost = (input_tokens / 1_000_000) * 0.50 + (output_tokens / 1_000_000) * 3.00

        lines.append("")
        lines.append(
            "Gemini API usage: "
            f"~{input_tokens} input tokens, ~{output_tokens} output tokens "
            f"(~${estimated_cost:.4f})"
        )

        self.logger.info("\n%s", "\n".join(lines))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Email Auto-Drafter")
    parser.add_argument(
        "--config",
        default="config.yaml",
        help="Path to config YAML file",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_config(Path(args.config))
    logger = setup_logging(config)
    logger.info("Starting email auto-drafter")

    drafter = EmailAutoDrafter(config, logger)
    drafter.run()

    logger.info("Email auto-drafter run completed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
