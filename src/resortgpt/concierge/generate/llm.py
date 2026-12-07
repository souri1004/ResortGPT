"""One small LLM interface with two implementations.

- AnthropicLLM: Claude through the official SDK, with structured outputs (the reply is parsed
  straight into a Pydantic model, so we never regex JSON out of free text).
- GeminiLLM / GroqLLM: Gemini or an open model on Groq, asked for JSON that is then validated
  against the same Pydantic model. FallbackLLM tries them in order.
- OfflineLLM: returns None for every call. Callers then use their deterministic fallback
  (keyword router, fact-based answer). Tests and demos without an API key run this way.

provider: auto -> every provider with a key, in order Claude > Gemini > Groq; none -> offline.
Keys can live in a .env file at the project root (it is git-ignored).
"""

from __future__ import annotations

import json
import os
import time
from typing import Protocol, TypeVar

import httpx
from pydantic import BaseModel, ValidationError

from resortgpt.common.config import Config, project_root
from resortgpt.common.logging import get_logger

log = get_logger(__name__)
T = TypeVar("T", bound=BaseModel)


class LLM(Protocol):
    name: str

    def structured(self, system: str, user: str, schema: type[T], max_tokens: int | None = None) -> T | None: ...


class OfflineLLM:
    name = "offline"

    def structured(self, system: str, user: str, schema: type[T], max_tokens: int | None = None) -> T | None:
        return None


class AnthropicLLM:
    def __init__(self, model: str, max_tokens: int = 4000):
        import anthropic

        self._anthropic = anthropic
        self.client = anthropic.Anthropic()
        self.model = model
        self.max_tokens = max_tokens
        self.name = f"anthropic:{model}"

    def structured(self, system: str, user: str, schema: type[T], max_tokens: int | None = None) -> T | None:
        a = self._anthropic
        try:
            response = self.client.messages.parse(
                model=self.model,
                max_tokens=max_tokens or self.max_tokens,
                system=system,                       # stable prompt text -> cached across turns
                messages=[{"role": "user", "content": user}],
                output_format=schema,
                cache_control={"type": "ephemeral"},
            )
        except a.BadRequestError as exc:
            log.error("Claude rejected the request: %s", exc.message)
            return None
        except a.AuthenticationError:
            log.error("Claude credentials are invalid; answering offline.")
            return None
        except a.RateLimitError:
            log.warning("Claude rate limit hit; answering offline for this turn.")
            return None
        except (a.APIStatusError, a.APIConnectionError) as exc:
            log.warning("Claude unavailable (%s); answering offline.", type(exc).__name__)
            return None
        if response.stop_reason == "refusal":
            log.warning("Claude declined this request; using the deterministic answer.")
            return None
        if response.stop_reason == "max_tokens":
            log.warning("Claude hit max_tokens; using the deterministic answer.")
            return None
        return response.parsed_output


def json_instructions(system: str, schema: type[BaseModel]) -> str:
    return (f"{system}\n\nReply with one JSON object only, matching this JSON schema:\n"
            f"{json.dumps(schema.model_json_schema())}")


class HttpJsonLLM:
    """Shared logic for HTTP providers: ask for JSON, validate it with Pydantic, retry once."""

    name = "http"

    def __init__(self, max_tokens: int = 4000):
        self.max_tokens = max_tokens
        self.http = httpx.Client(timeout=60)

    def _post(self, system: str, user: str, max_tokens: int) -> httpx.Response: ...
    def _text(self, data: dict) -> str: ...

    def structured(self, system: str, user: str, schema: type[T], max_tokens: int | None = None) -> T | None:
        system = json_instructions(system, schema)
        for attempt in range(2):                    # one retry: rate limit, overload or malformed JSON
            try:
                r = self._post(system, user, max_tokens or self.max_tokens)
            except httpx.HTTPError as exc:
                log.warning("%s unreachable (%s)", self.name, type(exc).__name__)
                return None
            if r.status_code == 503 and attempt == 0:          # overloaded: retry once; quota (429) goes to the next provider
                time.sleep(min(float(r.headers.get("retry-after", 2)), 10))
                continue
            if r.status_code != 200:
                log.warning("%s returned %s: %s", self.name, r.status_code, r.text[:200])
                return None
            try:
                return schema.model_validate_json(self._text(r.json()))
            except (ValidationError, KeyError, IndexError, ValueError) as exc:
                log.warning("%s reply did not match %s (%s)", self.name, schema.__name__, type(exc).__name__)
        return None


class GeminiLLM(HttpJsonLLM):
    def __init__(self, model: str, max_tokens: int = 4000):
        super().__init__(max_tokens)
        self.key, self.model, self.name = os.environ["GOOGLE_API_KEY"], model, f"gemini:{model}"

    def _post(self, system, user, max_tokens):
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
        return self.http.post(url, headers={"x-goog-api-key": self.key}, json={
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": user}]}],
            "generationConfig": {"responseMimeType": "application/json", "temperature": 0,
                                 "maxOutputTokens": max_tokens}})

    def _text(self, data):
        return "".join(p.get("text", "") for p in data["candidates"][0]["content"]["parts"])


class GroqLLM(HttpJsonLLM):
    def __init__(self, model: str, max_tokens: int = 4000):
        super().__init__(max_tokens)
        self.key, self.model, self.name = os.environ["GROQ_API_KEY"], model, f"groq:{model}"

    def _post(self, system, user, max_tokens):
        return self.http.post("https://api.groq.com/openai/v1/chat/completions",
                              headers={"Authorization": f"Bearer {self.key}"}, json={
                                  "model": self.model, "max_tokens": max_tokens, "temperature": 0,
                                  "response_format": {"type": "json_object"},
                                  "messages": [{"role": "system", "content": system},
                                               {"role": "user", "content": user}]})

    def _text(self, data):
        return data["choices"][0]["message"]["content"]


class FallbackLLM:
    """Try each provider in order; the first valid answer wins (e.g. Gemini, then Groq)."""

    def __init__(self, llms: list):
        self.llms = llms
        self.name = " > ".join(m.name for m in llms)

    def structured(self, system: str, user: str, schema: type[T], max_tokens: int | None = None) -> T | None:
        for m in self.llms:
            out = m.structured(system, user, schema, max_tokens)
            if out is not None:
                return out
        return None


def load_dotenv() -> None:
    """Read KEY=value lines from .env into the environment (existing variables win)."""
    path = project_root() / ".env"
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                key, value = line.split("=", 1)
                os.environ.setdefault(key.strip(), value.strip())


def has_credentials() -> bool:
    return bool(os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"))


def make_llm(cfg: Config) -> LLM:
    """provider: auto uses every provider that has a key, in order Claude > Gemini > Groq."""
    load_dotenv()
    provider = os.environ.get("RESORTGPT_LLM", cfg.get_in("llm", "provider", default="auto"))
    max_tokens = cfg.get_in("llm", "max_tokens", default=4000)
    builders = {
        "anthropic": (has_credentials, lambda: AnthropicLLM(cfg.get_in("llm", "model", default="claude-opus-5-5"), max_tokens)),
        "gemini": (lambda: bool(os.environ.get("GOOGLE_API_KEY")),
                   lambda: GeminiLLM(cfg.get_in("llm", "gemini_model", default="gemini-3.5-flash"), max_tokens)),
        "groq": (lambda: bool(os.environ.get("GROQ_API_KEY")),
                 lambda: GroqLLM(cfg.get_in("llm", "groq_model", default="openai/gpt-oss-120b"), max_tokens)),
    }
    names = list(builders) if provider == "auto" else [provider] if provider in builders else []
    llms = []
    for n in names:
        available, build = builders[n]
        if available():
            try:
                llms.append(build())
            except Exception as exc:
                log.warning("Could not create the %s client (%s)", n, exc)
    if not llms:
        return OfflineLLM()
    return llms[0] if len(llms) == 1 else FallbackLLM(llms)
