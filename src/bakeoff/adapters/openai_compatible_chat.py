"""One chat completion from an OpenAI-compatible server, shared by the generator and the agents.

llama.cpp's `llama-server`, Ollama, LM Studio and vLLM all serve `/v1/chat/completions`, so the
box's model is reached the same way whichever of them serves it, with the standard library only.
Token counts are the server's own `usage`, never estimated, and every request carries a timeout,
because on 2026-09-24 a network read with none hung a sweep for good.
"""

from __future__ import annotations

import http.client
import json
import urllib.error
import urllib.request
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from bakeoff.domain.errors import GeneratorUnavailableError, InvalidConfigurationError

COMPLETIONS_PATH = "/v1/chat/completions"


@dataclass(frozen=True, slots=True)
class LocalServerOptions:
    """ARCHITECTURE 7's `GeneratorOptions` for a model served on the box."""

    base_url: str
    """Where the server listens, e.g. `http://127.0.0.1:8080`."""
    model: str
    """The name the server knows the model by; recorded as the model version."""
    temperature: float
    max_output_tokens: int
    timeout_seconds: float

    def __post_init__(self) -> None:
        if not self.base_url.startswith(("http://", "https://")):
            raise InvalidConfigurationError(f"the server url {self.base_url!r} is not http(s)")
        if not self.model.strip():
            raise InvalidConfigurationError("the local server needs the model name it serves")
        if self.timeout_seconds <= 0:
            raise InvalidConfigurationError("a request without a timeout can hang a run for good")


@dataclass(frozen=True, slots=True)
class ChatMessage:
    role: str
    content: str


@dataclass(frozen=True, slots=True)
class ChatCompletion:
    content: str
    input_token_count: int
    output_token_count: int
    finish_reason: str | None
    """Why the server stopped writing: `stop` at the reply's own end, `length` at `max_tokens`.
    None when the server does not say, which some OpenAI-compatible servers do not."""


def complete_chat(
    options: LocalServerOptions, messages: Sequence[ChatMessage], asked_for: str
) -> ChatCompletion:
    """`asked_for` names the case in any refusal, so a failure says which query it was."""
    body = {
        "model": options.model,
        "messages": [{"role": message.role, "content": message.content} for message in messages],
        "temperature": options.temperature,
        "max_tokens": options.max_output_tokens,
        "stream": False,
    }
    request = urllib.request.Request(
        options.base_url.rstrip("/") + COMPLETIONS_PATH,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    # A server fails in more ways than `URLError`: it closes the connection before answering or
    # partway through the body (`http.client.HTTPException`, `ConnectionError`), times out
    # (`TimeoutError`; both are `OSError`s), or sends a body that is not UTF-8 or not JSON
    # (`ValueError`). Each means this server gave no completion, and must reach the run named so.
    try:
        with urllib.request.urlopen(request, timeout=options.timeout_seconds) as reply:
            completion = json.loads(reply.read().decode("utf-8"))
    except (urllib.error.URLError, http.client.HTTPException, OSError, ValueError) as failure:
        raise GeneratorUnavailableError(
            f"{options.base_url}: no completion ({failure!r})"
        ) from failure
    return _read_completion(asked_for, completion)


def _read_completion(asked_for: str, completion: object) -> ChatCompletion:
    try:
        if not isinstance(completion, Mapping):
            raise TypeError("the reply is not an object")
        choice = completion["choices"][0]
        if not isinstance(choice, Mapping):
            raise TypeError("the reply's choice is not an object")
        content = choice["message"]["content"]
        finish_reason = choice.get("finish_reason")
        usage = completion["usage"]
        input_token_count = usage["prompt_tokens"]
        output_token_count = usage["completion_tokens"]
    except (KeyError, IndexError, TypeError) as absent:
        raise GeneratorUnavailableError(
            f"{asked_for}: the server's reply lacks a message or its token usage ({absent}); "
            "token counts are measured, never estimated"
        ) from absent
    if (
        not isinstance(content, str)
        or not all(isinstance(count, int) for count in (input_token_count, output_token_count))
        or not isinstance(finish_reason, str | None)
    ):
        raise GeneratorUnavailableError(f"{asked_for}: the server's reply is malformed")
    return ChatCompletion(
        content=content,
        input_token_count=input_token_count,
        output_token_count=output_token_count,
        finish_reason=finish_reason,
    )
