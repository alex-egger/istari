"""Provider resolution: keys come from the environment and never leak."""

from __future__ import annotations

import time

import pytest
from langchain_anthropic import ChatAnthropic
from langchain_openai import ChatOpenAI

from istari.agent.provider import (
    ProviderConfig,
    build_model,
    refuses_stream_options,
    resolve_config,
    without_stream_usage,
)
from tests.support.fake_llama import FakeLlama


def test_local_is_the_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ISTARI_PROVIDER", raising=False)
    monkeypatch.delenv("ISTARI_LOCAL_MODEL", raising=False)
    monkeypatch.delenv("ISTARI_LOCAL_BASE_URL", raising=False)

    config = resolve_config()

    assert config.provider == "local"
    assert config.model == "occ-4b"
    assert config.base_url == "http://127.0.0.1:8080/v1"


def test_unknown_provider_is_refused() -> None:
    with pytest.raises(ValueError, match="unknown provider"):
        resolve_config("gemini")


def test_hosted_providers_require_a_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        resolve_config("openai")


def test_a_key_never_appears_in_a_repr(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-not-a-real-key")
    monkeypatch.setenv("OPENAI_MODEL", "gpt-test")

    config = resolve_config("openai")

    assert "sk-not-a-real-key" not in repr(config)
    assert "sk-not-a-real-key" not in config.model_dump_json()


def test_local_gets_llama_options_and_hosted_does_not(monkeypatch: pytest.MonkeyPatch) -> None:
    local = build_model(resolve_config("local"))
    assert isinstance(local, ChatOpenAI)
    assert getattr(local, "extra_body", None) == {"chat_template_kwargs": {"enable_thinking": False}}

    monkeypatch.setenv("OPENAI_API_KEY", "sk-not-a-real-key")
    monkeypatch.setenv("OPENAI_MODEL", "gpt-test")
    hosted = build_model(resolve_config("openai", base_url="https://proxy.invalid/v1"))

    assert not getattr(hosted, "extra_body", None)


def test_anthropic_model_is_built_without_a_request(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-not-a-real-key")
    monkeypatch.setenv("ANTHROPIC_MODEL", "claude-test")

    model = build_model(resolve_config("anthropic"))

    assert type(model).__name__ == "ChatAnthropic"


def test_anthropic_is_pointed_at_the_base_url_it_is_given(
        monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-not-a-real-key")

    model = build_model(resolve_config("anthropic", model="claude-test",
                                       base_url="http://127.0.0.1:9"))

    assert isinstance(model, ChatAnthropic)
    # The SDK client is what sends the request: a value that stopped at the
    # langchain model would be a decoration rather than an endpoint, and the
    # request would go to api.anthropic.com whatever the base URL said.
    assert str(model._client.base_url) == "http://127.0.0.1:9"


def test_openai_base_url_is_read_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-not-a-real-key")
    monkeypatch.setenv("OPENAI_MODEL", "gpt-test")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://openrouter.ai/api/v1")

    config = resolve_config("openai")

    assert config.base_url == "https://openrouter.ai/api/v1"


def test_an_explicit_base_url_wins_over_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-not-a-real-key")
    monkeypatch.setenv("OPENAI_MODEL", "gpt-test")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://openrouter.ai/api/v1")

    config = resolve_config("openai", base_url="http://127.0.0.1:8080/v1")

    assert config.base_url == "http://127.0.0.1:8080/v1"


def test_anthropic_does_not_inherit_the_openai_base_url(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-not-a-real-key")
    monkeypatch.setenv("ANTHROPIC_MODEL", "claude-test")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://openrouter.ai/api/v1")

    assert resolve_config("anthropic").base_url is None


# ---------- what a stream is asked for ----------

def test_a_stream_is_asked_for_its_usage_and_the_copy_is_not(
        monkeypatch: pytest.MonkeyPatch) -> None:
    """The context budget reads usage, and a gateway that refuses the field gets a copy that does not ask."""
    model = build_model(resolve_config("local"))
    assert isinstance(model, ChatOpenAI)
    assert model.stream_usage is True

    unasked = without_stream_usage(model)

    assert unasked is not None and getattr(unasked, "stream_usage", None) is False
    assert model.stream_usage is True, "one gateway's refusal must not change what the next run sends"
    assert without_stream_usage(unasked) is None, "a model that does not ask has nothing to take back"
    assert without_stream_usage(object()) is None  # ty: ignore[invalid-argument-type]


class _Refusal(Exception):
    """What a client raises for a status it will not retry."""

    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status_code = status


def test_only_a_400_that_names_the_field_is_a_refusal() -> None:
    assert refuses_stream_options(
        _Refusal(400, "Unrecognized request argument supplied: stream_options"))
    assert not refuses_stream_options(_Refusal(400, "context length exceeded"))
    assert not refuses_stream_options(_Refusal(500, "stream_options"))


# ---------- resilience ----------
#
# A hung server must not hang a run and a transient failure must not cost a step.
# Both are checked against the fake server over a real socket, because the knobs
# only mean anything once they reach the client that enforces them.

def _config(fake: FakeLlama) -> ProviderConfig:
    return resolve_config("local", model="fake", base_url=f"{fake.cfg.base_url}/v1")


def test_the_timeout_and_retries_reach_the_openai_client() -> None:
    model = build_model(resolve_config("local"), timeout_s=12.5, max_retries=5)

    assert isinstance(model, ChatOpenAI)
    assert (model.request_timeout, model.max_retries) == (12.5, 5)
    # The SDK client is what applies them: a value that stopped at the langchain
    # model would be a decoration rather than a bound.
    assert (model.root_client.timeout, model.root_client.max_retries) == (12.5, 5)


def test_the_timeout_and_retries_reach_the_anthropic_model(
        monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-not-a-real-key")
    monkeypatch.setenv("ANTHROPIC_MODEL", "claude-test")

    model = build_model(resolve_config("anthropic"), timeout_s=7.0, max_retries=1)

    assert isinstance(model, ChatAnthropic)
    assert (model.default_request_timeout, model.max_retries) == (7.0, 1)


@pytest.mark.parametrize(("retries", "attempts"), [(0, 1), (1, 2)])
def test_a_hung_server_ends_the_call_instead_of_hanging_the_run(retries: int,
                                                                attempts: int) -> None:
    with FakeLlama(hang_s=1.0) as fake:
        model = build_model(_config(fake), timeout_s=0.2, max_retries=retries)
        started = time.perf_counter()

        # Without the timeout this call would succeed, a second later.
        with pytest.raises(Exception, match="timed out"):
            model.invoke("hello")

        elapsed = time.perf_counter() - started

    assert elapsed < 1.0, "the call ended on the timeout, not on the server's answer"
    assert len(fake.requests) == attempts, "a timed-out call is retried too"


@pytest.mark.parametrize(("retries", "attempts"), [(0, 1), (1, 2)])
def test_a_transient_failure_is_retried_as_often_as_asked(retries: int, attempts: int) -> None:
    with FakeLlama(fail_status=500) as fake:
        model = build_model(_config(fake), max_retries=retries)

        with pytest.raises(Exception, match="500"):
            model.invoke("hello")

    assert len(fake.requests) == attempts, "the client default would have made three attempts"
