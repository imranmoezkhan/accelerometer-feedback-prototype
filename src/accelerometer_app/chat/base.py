"""Stable interface shared by the local LLM and deterministic fallback."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Protocol, runtime_checkable


@dataclass(frozen=True)
class ProviderHealth:
    available: bool
    provider: str
    model: str | None
    detail: str


@runtime_checkable
class ChatProvider(Protocol):
    def health_check(self) -> ProviderHealth: ...

    def respond(self, question: str, facts: Mapping[str, object]) -> str: ...