"""Chat model clients built from model profiles in config.yaml (used by LLM-judge evaluators)."""

from __future__ import annotations

from typing import Any

from .errors import UserError

SUPPORTED_PROVIDERS = ("openai", "openai_compatible", "openrouter")


class ChatModel:
    """A chat model behind an OpenAI-compatible API (OpenAI, vLLM, Ollama, etc.)."""

    def __init__(self, profile_name: str, profile: dict[str, Any]):
        provider = profile.get("provider", "openai")
        if provider not in SUPPORTED_PROVIDERS:
            raise UserError(
                f"Model profile '{profile_name}': provider '{provider}' is not supported yet "
                f"(supported: {', '.join(SUPPORTED_PROVIDERS)})"
            )
        if not profile.get("model"):
            raise UserError(f"Model profile '{profile_name}' needs 'model'")
        from openai import OpenAI

        self.profile_name = profile_name
        self.model = str(profile["model"])
        self.temperature = float(profile.get("temperature", 0.0))
        self.max_tokens = profile.get("max_tokens")
        self.extra_body = profile.get("extra_body")
        self._client = OpenAI(
            api_key=profile.get("api_key") or "EMPTY",
            base_url=profile.get("base_url"),
            timeout=float(profile.get("timeout_s", 120)),
            max_retries=int(profile.get("max_retries", 3)),
        )

    def complete(self, prompt: str, system_prompt: str | None = None) -> tuple[str, dict[str, int]]:
        """Return the reply text and the tokens used ({"input": n, "output": n})."""
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        kwargs: dict[str, Any] = {"model": self.model, "messages": messages, "temperature": self.temperature}
        if self.max_tokens:
            kwargs["max_tokens"] = int(self.max_tokens)
        if self.extra_body:
            kwargs["extra_body"] = self.extra_body
        response = self._client.chat.completions.create(**kwargs)
        usage = response.usage
        tokens = {
            "input": int(getattr(usage, "prompt_tokens", 0) or 0),
            "output": int(getattr(usage, "completion_tokens", 0) or 0),
        }
        return response.choices[0].message.content or "", tokens
