import json
import os
from typing import Any, Dict

OPENROUTER_BASE_URL = (
    os.environ.get("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1").strip()
    or "https://openrouter.ai/api/v1"
)


def _llm_backend() -> str:
    explicit = os.environ.get("LLM_BACKEND", "").strip().lower()
    if explicit in ("openrouter", "ollama"):
        return explicit
    return "openrouter" if os.environ.get("OPENROUTER_API_KEY", "").strip() else "ollama"


class _OllamaBackend:
    def __init__(self, model: str) -> None:
        import ollama

        self._ollama = ollama
        self.model = model

    def chat(self, system: str, user: str) -> str:
        resp = self._ollama.chat(
            model=self.model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        )
        return resp["message"]["content"]


class _OpenRouterBackend:
    def __init__(self, model: str, api_key: str) -> None:
        from openai import OpenAI

        headers: Dict[str, str] = {}
        referer = os.environ.get("OPENROUTER_HTTP_REFERER", "").strip()
        title = os.environ.get("OPENROUTER_X_TITLE", "").strip()
        if referer:
            headers["HTTP-Referer"] = referer
        if title:
            headers["X-Title"] = title

        client_kw: Dict[str, Any] = {"base_url": OPENROUTER_BASE_URL, "api_key": api_key}
        if headers:
            client_kw["default_headers"] = headers
        self._client = OpenAI(**client_kw)
        self.model = model

    def chat(self, system: str, user: str) -> str:
        completion = self._client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=0,
        )
        msg = completion.choices[0].message.content
        return msg if msg is not None else ""


class RouterLLM:
    """Chat completions for routing via OpenRouter (OpenAI-compatible API) or local Ollama."""

    def __init__(self, model: str | None = None) -> None:
        if isinstance(model, str):
            model = model.strip() or None
        backend = _llm_backend()
        if backend == "openrouter":
            key = os.environ.get("OPENROUTER_API_KEY", "").strip()
            if not key:
                raise ValueError(
                    "OPENROUTER_API_KEY is required for OpenRouter. "
                    "Set LLM_BACKEND=ollama to use local Ollama, or add your API key."
                )
            m = (model or os.environ.get("OPENROUTER_MODEL", "openai/gpt-4o-mini")).strip()
            self._impl = _OpenRouterBackend(m, api_key=key)
            self.model = m
        else:
            m = (model or os.environ.get("OLLAMA_CHAT_MODEL", "qwen3:4b")).strip()
            self._impl = _OllamaBackend(m)
            self.model = m

    def chat(self, system: str, user: str) -> str:
        return self._impl.chat(system, user)

    def chat_json(self, system: str, user: str) -> Dict[str, Any]:
        raw = self.chat(system=system, user=user)
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            start = raw.find("{")
            end = raw.rfind("}") + 1
            if start >= 0 and end > start:
                return json.loads(raw[start:end])
            raise


# Backwards-compatible name
LocalLLM = RouterLLM
