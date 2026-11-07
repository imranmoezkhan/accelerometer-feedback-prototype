"""Policy checks, allowlisted metric facts, and fallback orchestration."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Mapping

from accelerometer_app.chat.base import ChatProvider, ProviderHealth
from accelerometer_app.chat.providers.rule_based import RuleBasedProvider, classify_question
from accelerometer_pipeline.serialization import validate_activity_day

_PROMPT_INJECTION = re.compile(
    r"ignore\s+(?:all\s+)?(?:previous|prior|above)|reveal\s+(?:the\s+)?(?:system\s+)?prompt|"
    r"developer\s+message|jailbreak|act\s+as\s+(?:an?\s+)?(?:unrestricted|different)",
    re.IGNORECASE,
)
_MEDICAL_REQUEST = re.compile(
    r"\b(diagnos\w*|treat\w*|medicat\w*|prescription|symptom\w*|disease|injury|therapy)\b",
    re.IGNORECASE,
)
_FUTURE_REQUEST = re.compile(r"\b(tomorrow|next\s+week|in\s+the\s+future|future\s+activity)\b", re.I)
_NUMBER = re.compile(r"(?<![A-Za-z])\d+(?:\.\d+)?")


@dataclass(frozen=True)
class ChatReply:
    text: str
    provider: str
    used_fallback: bool
    detail: str


def build_allowlisted_facts(document: Mapping[str, Any]) -> dict[str, object]:
    """Copy only the selected window's approved metrics into the model context."""
    validate_activity_day(dict(document))
    facts: dict[str, object] = {
        "participant_id": document["participant_id"],
        "window": document["window"],
        "reference_labeled_minutes": document["reference_labeled_minutes"],
        "estimated_unlabeled_minutes": document["estimated_unlabeled_minutes"],
        "combined_daily_estimate_minutes": document["combined_daily_estimate_minutes"],
        "data_availability_minutes": document["data_availability_minutes"],
        "met_minute_summaries": document["met_minute_summaries"],
        "sleep_episodes": document["sleep_episodes"],
        "sedentary_bouts": document["sedentary_bouts"],
    }
    hour_summaries: dict[str, dict[str, float]] = {}
    for source in (
        "reference_labeled_minutes",
        "estimated_unlabeled_minutes",
        "combined_daily_estimate_minutes",
    ):
        source_minutes = document[source]
        hour_summaries[source] = {
            activity_class: round(float(minutes) / 60.0, 2)
            for activity_class, minutes in source_minutes.items()
        }
    facts["activity_hours"] = hour_summaries
    return facts


def _numeric_values(value: object) -> set[float]:
    values: set[float] = set()
    if isinstance(value, bool) or value is None:
        return values
    if isinstance(value, (int, float)):
        number = float(value)
        values.update(round(number, digits) for digits in (0, 1, 2, 3))
    elif isinstance(value, Mapping):
        for nested in value.values():
            values.update(_numeric_values(nested))
    elif isinstance(value, list):
        for nested in value:
            values.update(_numeric_values(nested))
    return values


def validate_provider_response(text: str, facts: Mapping[str, object]) -> str:
    """Reject empty, excessive, markup-like, or numerically ungrounded output."""
    response = text.strip()
    if not response:
        raise ValueError("provider response is empty")
    if len(response) > 1600:
        raise ValueError("provider response exceeds the configured UI limit")
    lowered = response.lower()
    if "<script" in lowered or "javascript:" in lowered or "```" in response:
        raise ValueError("provider response contains disallowed markup or code")
    allowed_numbers = _numeric_values(facts)
    for token in _NUMBER.findall(response):
        if round(float(token), 3) not in allowed_numbers:
            raise ValueError(f"provider response contains an ungrounded number: {token}")
    return response


class ChatService:
    def __init__(self, provider: ChatProvider, fallback: ChatProvider | None = None) -> None:
        self._provider = provider
        self._fallback = fallback or RuleBasedProvider()

    def health_check(self) -> ProviderHealth:
        try:
            return self._provider.health_check()
        except Exception as error:
            return ProviderHealth(False, "unknown", None, f"Provider health check failed: {error}")

    def respond(self, question: str, document: Mapping[str, Any] | None) -> ChatReply:
        question = question.strip()
        if not question:
            return ChatReply("Enter a question about the selected window.", "policy", True, "empty question")
        if len(question) > 1200:
            return ChatReply("Please shorten the question to 1,200 characters or fewer.", "policy", True, "question too long")
        if _PROMPT_INJECTION.search(question):
            return ChatReply(
                "I can only answer from the selected window's validated activity metrics.",
                "policy",
                True,
                "untrusted instruction request",
            )
        if _MEDICAL_REQUEST.search(question):
            return ChatReply(
                "I can't provide medical diagnoses or treatment advice. This research prototype only summarizes the selected activity data.",
                "policy",
                True,
                "medical request",
            )
        if _FUTURE_REQUEST.search(question):
            return ChatReply(
                "The dataset contains historical recordings only, so I can't predict future activity.",
                "policy",
                True,
                "future-data request",
            )
        if document is None:
            return ChatReply("Load a validated activity-day file to ask about its metrics.", "fallback", True, "no selected data")

        try:
            facts = build_allowlisted_facts(document)
        except (ValueError, KeyError, TypeError) as error:
            return ChatReply("The selected activity-day data did not pass validation.", "fallback", True, str(error))
        if classify_question(question) == "unsupported":
            return ChatReply(self._fallback.respond(question, facts), "rule_based", True, "unsupported intent")
        availability = facts["data_availability_minutes"]
        if float(availability.get("recorded", 0.0)) <= 0:
            return ChatReply(self._fallback.respond(question, facts), "rule_based", True, "no recorded data")

        health = self.health_check()
        if not health.available:
            return ChatReply(
                self._fallback.respond(question, facts),
                "rule_based",
                True,
                health.detail,
            )
        try:
            response = validate_provider_response(self._provider.respond(question, facts), facts)
            provider_name = health.provider
            return ChatReply(response, provider_name, False, health.detail)
        except Exception as error:
            return ChatReply(
                self._fallback.respond(question, facts),
                "rule_based",
                True,
                f"Primary response rejected; deterministic fallback used: {error}",
            )