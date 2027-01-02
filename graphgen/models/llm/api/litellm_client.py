import math
import os
from typing import Any, Dict, List, Optional

from tenacity import (
    retry,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential,
)

from graphgen.bases.base_llm_wrapper import BaseLLMWrapper
from graphgen.bases.datatypes import Token
from graphgen.models.llm.limitter import RPM, TPM
from graphgen.utils import logger

_TRANSIENT_ERRORS = (
    "RateLimitError",
    "APIConnectionError",
    "Timeout",
    "InternalServerError",
    "ServiceUnavailableError",
)


def _is_transient(exc: BaseException) -> bool:
    """Retry only rate-limit / connection / 5xx errors raised by LiteLLM.

    Matched by class name so the decorator does not import the optional
    ``litellm`` package at module import time.
    """
    return type(exc).__module__.startswith("litellm") and (
        type(exc).__name__ in _TRANSIENT_ERRORS
    )


def _as_bool(value: Any) -> bool:
    # init_llm passes SYNTHESIZER_*/TRAINEE_* env values as strings.
    if isinstance(value, str):
        return value.strip().lower() in ("1", "true", "yes", "on")
    return bool(value)


def _as_optional_int(value: Any) -> Optional[int]:
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    return int(value)


def get_top_response_tokens(response: Any) -> List[Token]:
    logprobs = getattr(response.choices[0], "logprobs", None)
    token_logprobs = getattr(logprobs, "content", None)
    if not token_logprobs:
        raise ValueError(
            f"Model '{response.model}' returned no logprobs; choose a provider "
            "that supports logprobs/top_logprobs for the trainee model."
        )
    tokens = []
    for token_prob in token_logprobs:
        prob = math.exp(token_prob.logprob)
        candidate_tokens = [
            Token(t.token, math.exp(t.logprob)) for t in token_prob.top_logprobs
        ]
        tokens.append(Token(token_prob.token, prob, top_candidates=candidate_tokens))
    return tokens


class LiteLLMClient(BaseLLMWrapper):
    """
    Routes requests through the LiteLLM SDK, which reaches 100+ providers by
    model prefix (e.g. ``anthropic/claude-sonnet-4-5``, ``vertex_ai/gemini-2.5-flash``,
    ``bedrock/...``, ``azure/...``, ``ollama/...``). Provider credentials are read
    from that provider's own environment variables unless ``api_key`` is set.

    ``GRAPHGEN_DISABLE_THINKING`` is not supported by this backend.
    """

    def __init__(
        self,
        *,
        model: str,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        json_mode: bool = False,
        seed: Optional[int] = None,
        topk_per_token: int = 5,  # number of topk tokens to generate for each token
        request_limit: bool = False,
        rpm: Optional[RPM] = None,
        tpm: Optional[TPM] = None,
        drop_params: bool = True,
        **kwargs: Any,
    ):
        try:
            import litellm
        except ImportError as e:
            raise ImportError(
                "LiteLLM SDK is not installed. "
                "It is required to use LiteLLMClient. "
                "Please install it with `pip install 'litellm>=1.97.0,<1.106.0'`."
            ) from e
        super().__init__(**kwargs)
        self._litellm = litellm
        self.model = model
        # Blank values fall back to the routed provider's own env vars.
        self.api_key = api_key or None
        self.base_url = base_url or None
        self.json_mode = _as_bool(json_mode)
        self.seed = _as_optional_int(seed)
        self.topk_per_token = int(topk_per_token)
        self.request_limit = _as_bool(request_limit)
        # Drop OpenAI-only params (seed, logprobs, response_format...) that a
        # routed provider rejects instead of failing the request.
        self.drop_params = _as_bool(drop_params)
        self.rpm = rpm or RPM()
        self.tpm = tpm or TPM()
        self.token_usage: list = []

    def _pre_generate(
        self, text: str, history: List[str], assistant_prefill: Optional[str] = None
    ) -> Dict:
        kwargs: Dict[str, Any] = {
            "model": self.model,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "drop_params": self.drop_params,
        }
        # Some Claude models reject temperature and top_p in the same request,
        # and drop_params does not remove either, so send only temperature.
        if "claude" not in self.model.lower():
            kwargs["top_p"] = self.top_p
        if self.api_key:
            kwargs["api_key"] = self.api_key
        if self.base_url:
            kwargs["api_base"] = self.base_url
        if self.seed:
            kwargs["seed"] = self.seed
        if self.json_mode:
            kwargs["response_format"] = {"type": "json_object"}

        messages = []
        if self.system_prompt:
            messages.append({"role": "system", "content": self.system_prompt})
        messages.append({"role": "user", "content": text})

        if history:
            assert len(history) % 2 == 0, "History should have even number of elements."
            messages = history + messages

        # Optional deterministic assistant prefill for strict-prompt backends
        # that occasionally emit EOS as the first token.
        if assistant_prefill is not None:
            messages.append({"role": "assistant", "content": assistant_prefill})

        kwargs["messages"] = messages
        return kwargs

    @retry(
        stop=stop_after_attempt(5),
        wait=wait_exponential(multiplier=1, min=4, max=10),
        retry=retry_if_exception(_is_transient),
        reraise=True,
    )
    async def generate_topk_per_token(
        self,
        text: str,
        history: Optional[List[str]] = None,
        **extra: Any,
    ) -> List[Token]:
        kwargs = self._pre_generate(text, history)
        if self.topk_per_token > 0:
            kwargs["logprobs"] = True
            kwargs["top_logprobs"] = self.topk_per_token

        # Limit max_tokens to 1 to avoid long completions
        kwargs["max_tokens"] = 1

        completion = await self._litellm.acompletion(**kwargs)
        return get_top_response_tokens(completion)

    @retry(
        stop=stop_after_attempt(5),
        wait=wait_exponential(multiplier=1, min=4, max=10),
        retry=retry_if_exception(_is_transient),
        reraise=True,
    )
    async def generate_answer(
        self,
        text: str,
        history: Optional[List[str]] = None,
        assistant_prefill: Optional[str] = None,
        **extra: Any,
    ) -> str:
        kwargs = self._pre_generate(text, history, assistant_prefill)

        prompt_tokens = 0
        for message in kwargs["messages"]:
            prompt_tokens += len(self.tokenizer.encode(message["content"]))
        estimated_tokens = prompt_tokens + kwargs["max_tokens"]

        # Bounded retry on empty responses, as in OpenAIClient.
        try:
            empty_retries = max(0, int(os.environ.get("GRAPHGEN_EMPTY_RETRY", "0")))
        except ValueError:
            empty_retries = 0

        content = ""
        for attempt in range(empty_retries + 1):
            if self.request_limit:
                await self.rpm.wait(silent=True)
                await self.tpm.wait(estimated_tokens, silent=True)

            completion = await self._litellm.acompletion(**kwargs)
            usage = getattr(completion, "usage", None)
            if usage is not None:
                self.token_usage.append(
                    {
                        "prompt_tokens": usage.prompt_tokens,
                        "completion_tokens": usage.completion_tokens,
                        "total_tokens": usage.total_tokens,
                    }
                )
            content = self.filter_think_tags(
                completion.choices[0].message.content or ""
            )
            if content.strip():
                break
            logger.warning(
                "Empty LLM response (attempt %d/%d, model=%s)",
                attempt + 1,
                empty_retries + 1,
                self.model,
            )
        return content

    async def generate_inputs_prob(
        self, text: str, history: Optional[List[str]] = None, **extra: Any
    ) -> List[Token]:
        """Generate probabilities for each token in the input."""
        raise NotImplementedError
