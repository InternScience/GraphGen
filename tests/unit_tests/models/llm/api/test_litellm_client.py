"""Tests for the LiteLLM SDK backend (litellm_api) with a stubbed ``litellm`` module."""

import asyncio
import math
import sys
import types
from types import SimpleNamespace

import pytest

from graphgen.models.llm.api import litellm_client
from graphgen.models.llm.api.litellm_client import LiteLLMClient


class _Tok:
    def encode(self, text):
        return list(text)


def _response(content="answer", logprobs=None, usage=True):
    return SimpleNamespace(
        model="anthropic/claude-sonnet-4-5",
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=content),
                logprobs=logprobs,
                finish_reason="stop",
            )
        ],
        usage=(
            SimpleNamespace(prompt_tokens=3, completion_tokens=2, total_tokens=5)
            if usage
            else None
        ),
    )


@pytest.fixture
def fake_litellm(monkeypatch):
    state = SimpleNamespace(calls=[], outcomes=[])

    async def acompletion(**kwargs):
        state.calls.append(kwargs)
        outcome = state.outcomes.pop(0) if state.outcomes else _response()
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    module = types.ModuleType("litellm")
    module.acompletion = acompletion
    monkeypatch.setitem(sys.modules, "litellm", module)
    return state


@pytest.fixture(autouse=True)
def no_retry_wait(monkeypatch):
    for name in ("generate_answer", "generate_topk_per_token"):
        method = getattr(LiteLLMClient, name)
        monkeypatch.setattr(method.retry, "sleep", lambda _: asyncio.sleep(0))


def _client(**overrides):
    config = {"model": "anthropic/claude-sonnet-4-5", "tokenizer": _Tok()}
    config.update(overrides)
    return LiteLLMClient(**config)


def test_generate_answer_kwargs(fake_litellm):
    client = _client(system_prompt="be precise", temperature=0.2, max_tokens=64)

    assert asyncio.run(client.generate_answer("hello")) == "answer"

    call = fake_litellm.calls[0]
    assert call["model"] == "anthropic/claude-sonnet-4-5"
    assert call["drop_params"] is True
    assert call["temperature"] == 0.2
    assert call["max_tokens"] == 64
    assert call["messages"] == [
        {"role": "system", "content": "be precise"},
        {"role": "user", "content": "hello"},
    ]
    # Credentials and endpoint come from the routed provider's env when unset.
    for key in ("api_key", "api_base", "seed", "response_format"):
        assert key not in call
    assert client.token_usage == [
        {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}
    ]


def test_explicit_credentials_endpoint_and_options(fake_litellm):
    client = _client(
        model="hosted_vllm/qwen3",
        api_key="secret",
        base_url="http://vllm.local:8000/v1",
        seed="7",
        json_mode="true",
        drop_params="false",
    )

    asyncio.run(client.generate_answer("hello"))

    call = fake_litellm.calls[0]
    assert call["api_key"] == "secret"
    assert call["api_base"] == "http://vllm.local:8000/v1"
    assert call["seed"] == 7
    assert call["response_format"] == {"type": "json_object"}
    assert call["drop_params"] is False


def test_env_string_flags_are_parsed(fake_litellm):
    """init_llm passes env values as strings; "False"/"" must not enable features."""
    client = _client(json_mode="False", request_limit="false", seed="", api_key="")

    asyncio.run(client.generate_answer("hello"))

    assert client.json_mode is False and client.request_limit is False
    call = fake_litellm.calls[0]
    assert (
        "response_format" not in call and "seed" not in call and "api_key" not in call
    )


def test_history_and_assistant_prefill(fake_litellm):
    client = _client()
    history = [
        {"role": "user", "content": "q1"},
        {"role": "assistant", "content": "a1"},
    ]

    asyncio.run(client.generate_answer("q2", history=history, assistant_prefill="{"))

    messages = fake_litellm.calls[0]["messages"]
    assert messages[:2] == history
    assert messages[-1] == {"role": "assistant", "content": "{"}


def test_think_tags_are_filtered(fake_litellm):
    fake_litellm.outcomes = [_response("<think>plan</think>final")]
    assert asyncio.run(_client().generate_answer("hello")) == "final"


@pytest.mark.parametrize(
    "model, sends_top_p",
    [
        ("anthropic/claude-sonnet-4-5", False),
        ("bedrock/anthropic.claude-sonnet-4-5-20250929-v1:0", False),
        ("gemini/gemini-2.5-flash", True),
        ("openai/gpt-4o-mini", True),
    ],
)
def test_claude_gets_temperature_without_top_p(fake_litellm, model, sends_top_p):
    asyncio.run(_client(model=model).generate_answer("hello"))

    call = fake_litellm.calls[0]
    assert "temperature" in call
    assert ("top_p" in call) is sends_top_p


def test_empty_response_is_retried(fake_litellm, monkeypatch):
    monkeypatch.setenv("GRAPHGEN_EMPTY_RETRY", "2")
    fake_litellm.outcomes = [_response(""), _response(None), _response("ok")]
    client = _client()

    assert asyncio.run(client.generate_answer("hello")) == "ok"
    assert len(fake_litellm.calls) == 3
    assert len(client.token_usage) == 3


def test_empty_response_is_not_retried_by_default(fake_litellm, monkeypatch):
    monkeypatch.delenv("GRAPHGEN_EMPTY_RETRY", raising=False)
    fake_litellm.outcomes = [_response("")]

    assert asyncio.run(_client().generate_answer("hello")) == ""
    assert len(fake_litellm.calls) == 1


def test_transient_errors_retry_and_others_do_not(fake_litellm):
    transient = type(
        "RateLimitError", (Exception,), {"__module__": "litellm.exceptions"}
    )
    auth = type(
        "AuthenticationError", (Exception,), {"__module__": "litellm.exceptions"}
    )

    fake_litellm.outcomes = [transient("busy"), _response("ok")]
    assert asyncio.run(_client().generate_answer("hello")) == "ok"
    assert len(fake_litellm.calls) == 2

    fake_litellm.calls.clear()
    fake_litellm.outcomes = [auth("bad key")]
    with pytest.raises(auth):
        asyncio.run(_client().generate_answer("hello"))
    assert len(fake_litellm.calls) == 1


def _logprobs():
    def lp(token, prob):
        return SimpleNamespace(token=token, logprob=math.log(prob))

    entry = SimpleNamespace(
        token="yes",
        logprob=math.log(0.8),
        top_logprobs=[lp("yes", 0.8), lp("no", 0.15)],
    )
    return SimpleNamespace(content=[entry])


def test_generate_topk_per_token(fake_litellm, monkeypatch):
    monkeypatch.delenv("GRAPHGEN_DISABLE_THINKING", raising=False)
    fake_litellm.outcomes = [_response("yes", logprobs=_logprobs())]

    tokens = asyncio.run(_client(topk_per_token="3").generate_topk_per_token("q"))

    call = fake_litellm.calls[0]
    assert call["logprobs"] is True and call["top_logprobs"] == 3
    assert call["max_tokens"] == 1
    assert "extra_body" not in call
    assert tokens[0].text == "yes"
    assert tokens[0].prob == pytest.approx(0.8)
    assert [c.text for c in tokens[0].top_candidates] == ["yes", "no"]


def test_missing_logprobs_raise_clear_error(fake_litellm):
    """Providers without logprobs (dropped by drop_params) fail loudly, not with AttributeError."""
    fake_litellm.outcomes = [_response("yes", logprobs=None)]

    with pytest.raises(ValueError, match="returned no logprobs"):
        asyncio.run(_client().generate_topk_per_token("q"))


def test_inputs_prob_not_implemented(fake_litellm):
    with pytest.raises(NotImplementedError):
        asyncio.run(_client().generate_inputs_prob("q"))


def test_missing_sdk_has_install_hint(monkeypatch):
    monkeypatch.setitem(sys.modules, "litellm", None)
    with pytest.raises(ImportError, match="litellm>=1.97.0,<1.106.0"):
        _client()


def test_service_actor_dispatches_litellm_backend(fake_litellm, monkeypatch):
    from graphgen.common import init_llm

    monkeypatch.setattr(init_llm, "Tokenizer", lambda model_name: _Tok())
    actor = init_llm.LLMServiceActor(
        "litellm_api", {"model": "vertex_ai/gemini-2.5-flash", "temperature": "0"}
    )

    assert isinstance(actor.llm_instance, LiteLLMClient)
    assert asyncio.run(actor.generate_answer("hello")) == "answer"
    assert fake_litellm.calls[0]["model"] == "vertex_ai/gemini-2.5-flash"


def test_lazy_import_map_exposes_client():
    from graphgen.models import llm

    assert llm.LiteLLMClient is litellm_client.LiteLLMClient


class TestRealLiteLLM:
    """Real SDK response objects, offline via ``mock_response``."""

    def test_generate_answer_parses_model_response(self, monkeypatch):
        monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
        litellm = pytest.importorskip("litellm")
        real = litellm.acompletion
        seen = []

        async def acompletion(**kwargs):
            seen.append(kwargs)
            return await real(**kwargs, mock_response="real sdk answer")

        monkeypatch.setattr(litellm, "acompletion", acompletion)
        client = LiteLLMClient(model="anthropic/claude-sonnet-4-5", tokenizer=_Tok())

        assert asyncio.run(client.generate_answer("hello")) == "real sdk answer"
        assert seen[0]["drop_params"] is True
        assert client.token_usage[0]["total_tokens"] > 0
