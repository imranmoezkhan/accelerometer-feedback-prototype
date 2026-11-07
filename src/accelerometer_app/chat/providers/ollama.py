"""Local Ollama chat provider using the configured model and bounded requests."""

from __future__ import annotations

import json
from collections.abc import Mapping

import requests

from accelerometer_app.chat.base import ProviderHealth
from accelerometer_pipeline.config import LLMSettings


class OllamaProvider:
    def __init__(self, settings: LLMSettings, system_prompt: str) -> None:
        self._settings = settings
        self._system_prompt = system_prompt
        self._base_url = settings.base_url.rstrip("/")

    def health_check(self) -> ProviderHealth:
        try:
            response = requests.get(
                f"{self._base_url}/api/tags",
                timeout=(self._settings.connect_timeout_seconds, self._settings.request_timeout_seconds),
            )
            response.raise_for_status()
            payload = response.json()
            models = payload.get("models", []) if isinstance(payload, dict) else []
            model_names = [
                str(model.get("name", model.get("model", "")))
                for model in models
                if isinstance(model, dict)
            ]
            found = any(
                name == self._settings.model_tag
                or name.startswith(f"{self._settings.model_tag}:")
                for name in model_names
            )
            if found:
                return ProviderHealth(True, "ollama", self._settings.model_tag, "Configured local model is ready.")
            return ProviderHealth(
                False,
                "ollama",
                self._settings.model_tag,
                f"Model {self._settings.model_tag} is not listed by the local Ollama service.",
            )
        except (requests.RequestException, ValueError) as error:
            return ProviderHealth(False, "ollama", self._settings.model_tag, f"Ollama is unavailable: {error}")

    def respond(self, question: str, facts: Mapping[str, object]) -> str:
        user_payload = json.dumps(
            {"question": question, "selected_window_facts": facts},
            ensure_ascii=True,
            allow_nan=False,
        )
        try:
            response = requests.post(
                f"{self._base_url}/api/chat",
                json={
                    "model": self._settings.model_tag,
                    "messages": [
                        {"role": "system", "content": self._system_prompt},
                        {"role": "user", "content": user_payload},
                    ],
                    "stream": False,
                    "options": {"num_predict": self._settings.max_output_tokens},
                },
                timeout=(self._settings.connect_timeout_seconds, self._settings.request_timeout_seconds),
            )
            response.raise_for_status()
            payload = response.json()
        except (requests.RequestException, ValueError) as error:
            raise RuntimeError(f"Ollama request failed: {error}") from error

        message = payload.get("message") if isinstance(payload, dict) else None
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, str) or not content.strip():
            raise ValueError("Ollama returned an empty or invalid message")
        return content.strip()