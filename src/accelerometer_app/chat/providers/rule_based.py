"""Deterministic answers from selected-window metrics, without model inference."""

from __future__ import annotations

import re
from collections.abc import Mapping

from accelerometer_app.chat.base import ProviderHealth

_ACTIVITY_TERMS = {
    "sleep": ("sleep", "sleeping", "rest"),
    "sedentary": ("sedentary", "sitting"),
    "light": ("light activity", "light-intensity", "light intensity"),
    "moderate_vigorous": (
        "moderate-vigorous",
        "moderate vigorous",
        "mvpa",
        "vigorous",
    ),
}


def classify_question(question: str) -> str:
    normalized = question.lower()
    if any(term in normalized for term in ("met-minute", "met minute", "met bound", "met-min")):
        return "met"
    if any(term in normalized for term in ("available", "missing", "labeled", "labelled", "data quality")):
        return "availability"
    for activity_class, terms in _ACTIVITY_TERMS.items():
        if any(term in normalized for term in terms):
            return activity_class
    if "activity" in normalized or "active" in normalized:
        return "activity_summary"
    return "unsupported"


def _minutes(value: object) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _format_minutes(value: object) -> str:
    return f"{_minutes(value):.1f} minutes"


def deterministic_answer(question: str, facts: Mapping[str, object]) -> str:
    intent = classify_question(question)
    availability = facts.get("data_availability_minutes", {})
    if not isinstance(availability, Mapping) or _minutes(availability.get("recorded")) <= 0:
        return "There is no recorded sensor data in this selected window, so I cannot summarize activity."

    if intent == "availability":
        return (
            f"This window contains {_format_minutes(availability.get('recorded'))} recorded, "
            f"{_format_minutes(availability.get('sensor_valid'))} sensor-valid, "
            f"{_format_minutes(availability.get('reference_labeled'))} reference-labeled, and "
            f"{_format_minutes(availability.get('valid_unlabeled'))} valid-unlabeled data. "
            f"Of the valid-unlabeled time, {_format_minutes(availability.get('estimated_unlabeled'))} "
            "is eligible for model estimates."
        )

    if intent == "met":
        summaries = facts.get("met_minute_summaries", {})
        if not isinstance(summaries, Mapping):
            return "MET category bounds are unavailable for this window."
        combined = summaries.get("combined_daily_estimate", {})
        if not isinstance(combined, Mapping):
            return "MET category bounds are unavailable for this window."
        categories = combined.get("categories", {})
        if not isinstance(categories, Mapping):
            return "MET category bounds are unavailable for this window."
        sentences = []
        labels = {"sedentary": "Sedentary", "light": "Light", "moderate_vigorous": "Moderate-to-vigorous"}
        for category in ("sedentary", "light", "moderate_vigorous"):
            bound = categories.get(category, {})
            if not isinstance(bound, Mapping):
                continue
            lower = _minutes(bound.get("met_minutes_lower"))
            upper = bound.get("met_minutes_upper_exclusive")
            if upper is None:
                text = f">={lower:.1f} MET-minutes; no finite upper bound"
            else:
                text = f">={lower:.1f} and <{_minutes(upper):.1f} MET-minutes"
            sentences.append(f"{labels[category]}: {text}")
        return "Category-implied bounds for the combined estimate: " + "; ".join(sentences) + ". These are bounds, not measured continuous MET values."

    if intent in _ACTIVITY_TERMS:
        label = "Moderate-to-vigorous" if intent == "moderate_vigorous" else intent.title()
        reference = facts.get("reference_labeled_minutes", {})
        estimated = facts.get("estimated_unlabeled_minutes", {})
        combined = facts.get("combined_daily_estimate_minutes", {})
        if not all(isinstance(source, Mapping) for source in (reference, estimated, combined)):
            return "Activity metrics are unavailable for this window."
        return (
            f"{label}: {_format_minutes(combined.get(intent))} combined estimate, including "
            f"{_format_minutes(reference.get(intent))} from reference labels and "
            f"{_format_minutes(estimated.get(intent))} estimated from unlabeled sensor-valid time."
        )

    if intent == "activity_summary":
        combined = facts.get("combined_daily_estimate_minutes", {})
        if not isinstance(combined, Mapping):
            return "Activity metrics are unavailable for this window."
        return "Combined daily estimates: " + "; ".join(
            f"{label.replace('_', ' ')} {_format_minutes(combined.get(label))}"
            for label in ("sleep", "sedentary", "light", "moderate_vigorous")
        ) + ". Reference and estimated sources are also available separately."

    return "I can answer about sleep, activity categories, MET bounds, and data availability for the selected window."


class RuleBasedProvider:
    def health_check(self) -> ProviderHealth:
        return ProviderHealth(True, "rule_based", None, "Deterministic local fallback is ready.")

    def respond(self, question: str, facts: Mapping[str, object]) -> str:
        return deterministic_answer(question, facts)