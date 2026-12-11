"""Chat-model construction for the three providers istari supports.

Local is the default and needs no key: llama-server speaks the OpenAI API, so
one client covers both it and the hosted service. Keys are read from the
environment, never from source, which is what .env.example documents.

The config is a frozen pydantic model and the key is a SecretStr, so a
ProviderConfig can be logged or serialised without leaking a credential.
"""

from __future__ import annotations

import os
from typing import Any, Final, Literal

from langchain_core.language_models import BaseChatModel
from pydantic import BaseModel, ConfigDict, SecretStr

type Provider = Literal["local", "openai", "anthropic"]
PROVIDERS: Final[tuple[Provider, ...]] = ("local", "openai", "anthropic")

DEFAULT_LOCAL_BASE_URL: Final[str] = "http://127.0.0.1:8080/v1"
DEFAULT_LOCAL_MODEL: Final[str] = "occ-4b"
LOCAL_PLACEHOLDER_KEY: Final[str] = "not-needed"

# A hung server must not hang a run, and a transient failure must not cost a
# step. 300s is far longer than a legitimate call: a ~3,000-token prompt costs
# about 20s of cold prefill on this machine, and the gate already allows 600s
# per attempt. Retries are the SDK default, made explicit - and a timed-out
# call is retried too, so the worst case is (retries + 1) x timeout.
DEFAULT_TIMEOUT_S: Final[float] = 300.0
DEFAULT_MAX_RETRIES: Final[int] = 2


class ProviderConfig(BaseModel):
    """Which endpoint and which model to talk to."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    provider: Provider
    model: str
    base_url: str | None = None
    api_key: SecretStr | None = None


def resolve_config(provider: str | None = None, model: str | None = None,
                   base_url: str | None = None) -> ProviderConfig:
    """Arguments first, then the environment, then the local defaults."""
    chosen = (provider or os.environ.get("ISTARI_PROVIDER") or "local").lower()
    if chosen not in PROVIDERS:
        raise ValueError(f"unknown provider {chosen!r}; expected one of {PROVIDERS}")

    if chosen == "local":
        return ProviderConfig(
            provider="local",
            model=model or os.environ.get("ISTARI_LOCAL_MODEL") or DEFAULT_LOCAL_MODEL,
            base_url=base_url or os.environ.get("ISTARI_LOCAL_BASE_URL") or DEFAULT_LOCAL_BASE_URL,
            api_key=SecretStr(LOCAL_PLACEHOLDER_KEY),
        )

    env_key = "OPENAI_API_KEY" if chosen == "openai" else "ANTHROPIC_API_KEY"
    env_model = "OPENAI_MODEL" if chosen == "openai" else "ANTHROPIC_MODEL"
    key = os.environ.get(env_key)
    if not key:
        raise ValueError(f"{env_key} is not set; see .env.example")
    name = model or os.environ.get(env_model)
    if not name:
        raise ValueError(f"no model given and {env_model} is not set; see .env.example")
    # An OpenAI-compatible endpoint is not always api.openai.com: a gateway such
    # as OpenRouter speaks the same API from another base URL, and a URL is
    # configuration rather than a secret, so it is read from the environment.
    # Anthropic is left alone: build_model does not pass it a base URL yet.
    resolved_base = base_url or (os.environ.get("OPENAI_BASE_URL") if chosen == "openai" else None)
    return ProviderConfig(provider=chosen, model=name, base_url=resolved_base,
                          api_key=SecretStr(key))


def build_model(config: ProviderConfig, *, temperature: float = 0.0,
                max_tokens: int = 1024, timeout_s: float = DEFAULT_TIMEOUT_S,
                max_retries: int = DEFAULT_MAX_RETRIES) -> BaseChatModel:
    """A chat model for this provider. No network call happens here.

    timeout_s bounds one request and max_retries bounds the retries the client
    makes inside it, so neither is silent: a server that stops answering ends
    the run as an error instead of hanging it.
    """
    api_key = config.api_key.get_secret_value() if config.api_key is not None else None

    if config.provider == "anthropic":
        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic(model=config.model, api_key=api_key,
                             temperature=temperature, max_tokens=max_tokens,
                             default_request_timeout=timeout_s, max_retries=max_retries)

    from langchain_openai import ChatOpenAI

    kwargs: dict[str, Any] = {"model": config.model, "api_key": api_key,
                              "temperature": temperature, "max_tokens": max_tokens,
                              "request_timeout": timeout_s, "max_retries": max_retries}
    if config.base_url:
        kwargs["base_url"] = config.base_url
    if config.provider == "local":
        # llama.cpp-specific. Hosted OpenAI rejects unknown body fields, so this
        # is attached only when we are talking to a local endpoint.
        kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}
    return ChatOpenAI(**kwargs)
