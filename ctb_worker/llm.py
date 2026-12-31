"""Connect to whichever language model worker.toml names."""

import ipaddress
import os
import re
from collections.abc import AsyncIterable
from typing import Any
from urllib.parse import urlsplit

import httpx2
from pydantic_ai import RunContext
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import ModelResponse
from pydantic_ai.models import Model, infer_model
from pydantic_ai.models.ollama import OllamaModel
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai_compatible import OpenAICompatibleProvider
from pydantic_ai.settings import ModelSettings
from pydantic_ai.usage import RequestUsage

from ctb_worker.config import LLM, ConfigError, Limits

# Below this, company files, tools and one web page hardly fit.
SMALL_WINDOW = 16_000


def connect(llm: LLM) -> list[Model]:
    """The model to work with, followed by the ones to fall back on."""
    try:
        first = _own_server(llm) if llm.base_url else _by_name(llm.name)
        return [first, *map(_by_name, llm.fallbacks)]
    except (UserError, ImportError, ValueError) as error:
        if key := re.search(r"`(\w+_API_KEY)` environment variable", str(error)):
            raise ConfigError(f"The model needs {key[1]}. Set it in .env, or choose another model.") from error
        raise ConfigError(f"Can't connect to a model: {error}") from error


def _by_name(name: str) -> Model:
    if ":" not in name:
        raise ConfigError(f"The model {name!r} needs its provider in front, such as openai:{name}.")
    if name.startswith("ollama:"):
        os.environ.setdefault("OLLAMA_BASE_URL", "http://localhost:11434/v1")
    return infer_model(name)


def _own_server(llm: LLM) -> Model:
    """Any server that speaks the OpenAI protocol, such as LM Studio, vLLM or a company gateway."""
    key = os.environ.get(llm.api_key_env, "") if llm.api_key_env else "none"
    if not key:
        raise ConfigError(f"model.api_key_env names {llm.api_key_env}, which isn't set.")
    provider = OpenAICompatibleProvider("custom", base_url=llm.base_url, api_key=key)
    return OpenAIChatModel(llm.name, provider=provider)


def model_settings(llm: LLM, window: int | None = None) -> ModelSettings:
    """`window` is the size of the context window, which the answer shares with the conversation."""
    longest_answer = min(llm.max_output_tokens, window * 3 // 10) if window else llm.max_output_tokens
    settings = ModelSettings(max_tokens=longest_answer)
    if llm.thinking != "default":
        settings["thinking"] = llm.thinking
    return settings


async def stream(_: RunContext[None], events: AsyncIterable[Any]) -> None:
    """Pass this as the event handler of a run. Answers then arrive bit by bit, so a long one can't time out."""
    async for _event in events:
        pass


def label(model: Model) -> str:
    return f"{model.system}:{model.model_name}"


def is_local(model: Model) -> bool:
    """Whether the model runs on this machine or network, where tokens cost nothing."""
    host = urlsplit(model.base_url or "").hostname or ""
    try:
        return ipaddress.ip_address(host).is_private
    except ValueError:
        return host in ("localhost", "host.docker.internal") or host.endswith(".local")


def price_known(model: Model) -> bool:
    if model.system == "openrouter":
        return True  # Every response says what it cost.
    response = ModelResponse(
        parts=[],
        usage=RequestUsage(input_tokens=1000, output_tokens=1000),
        model_name=model.model_name,
        provider_name=model.system,
        provider_url=model.base_url,
    )
    try:
        response.cost()
    except LookupError:
        return False
    return True


def check_budget(models: list[Model], limits: Limits) -> None:
    """Refuse a model whose spending the daily budget couldn't stop."""
    unknown = [label(model) for model in models if not is_local(model) and not price_known(model)]
    if unknown and not limits.tokens_per_day:
        raise ConfigError(
            f"No price is known for {', '.join(unknown)}, so limits.usd_per_day couldn't stop it. "
            "Set limits.tokens_per_day in worker.toml as well."
        )


async def context_window(models: list[Model], llm: LLM) -> int | None:
    """How many tokens fit into the smallest of the models, where that is known."""
    if llm.context_window:
        return llm.context_window
    windows = [await _ollama_window(m) if isinstance(m, OllamaModel) else m.context_window for m in models]
    return min((window for window in windows if window), default=None)


async def _ollama_window(model: OllamaModel) -> int | None:
    """Ask Ollama how much context it gives the model.

    It is often far less than the model can take, and Ollama silently drops the oldest
    messages, instructions included, when a conversation outgrows it.
    """
    server = (model.base_url or "").rstrip("/").removesuffix("/v1")
    try:
        async with httpx2.AsyncClient(base_url=server, timeout=300) as client:
            # Without a prompt, this only loads the model. Its context is known after that.
            (await client.post("/api/generate", json={"model": model.model_name})).raise_for_status()
            loaded = (await client.get("/api/ps")).json()["models"]
    except (httpx2.HTTPError, ValueError, KeyError):
        return None
    name = model.model_name if ":" in model.model_name else f"{model.model_name}:latest"
    return next((entry.get("context_length") for entry in loaded if entry["model"] == name), None)
