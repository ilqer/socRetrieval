"""One chat completion from an OpenAI-compatible server, shared by the generator and the agents.

llama.cpp's `llama-server`, Ollama, LM Studio and vLLM all serve `/v1/chat/completions`, so the
box's model is reached the same way whichever of them serves it, with the standard library only.
Token counts are the server's own `usage`, never estimated, and every request carries a timeout,
because on 2026-09-24 a network read with none hung a sweep for good.

Asked to (`LocalServerOptions.top_logprobs`), the request carries the OpenAI fields `logprobs` and
`top_logprobs`, and each token the reply was written in comes back with the likeliest tokens the
model could have written in its place (`WrittenToken`). Ollama has returned them on this endpoint
since 0.12.11; llama.cpp and vLLM return them too. They are read leniently: nothing the run scores
rests on them, so a server that sends none, or sends them in a shape this does not know, leaves
them out rather than failing a reply that is otherwise whole.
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
    reasoning_effort: str | None = None
    """Sent as `reasoning_effort` when set; `none` switches a reasoning model's thinking off.

    It changes what is measured as much as the model does (Qwen3-8B on Ollama: 48 s a case
    thinking, 3 s not, measured 2026-09-24), so it is part of the model's recorded identity
    (`served_model_identity`) and a run with it and one without are never pooled. None sends
    nothing and leaves the server's default, which is recorded as such."""
    top_logprobs: int | None = None
    """Sent with `logprobs: true` when set: how many of the likeliest tokens the server lists at
    each position of the reply. Asking changes no token the model writes, so it is not part of the
    model's recorded identity. None asks for none."""

    def __post_init__(self) -> None:
        if not self.base_url.startswith(("http://", "https://")):
            raise InvalidConfigurationError(f"the server url {self.base_url!r} is not http(s)")
        if not self.model.strip():
            raise InvalidConfigurationError("the local server needs the model name it serves")
        if self.timeout_seconds <= 0:
            raise InvalidConfigurationError("a request without a timeout can hang a run for good")


def served_model_identity(options: LocalServerOptions) -> str:
    """The model's name as a run records it: the served name and how it was asked to reason."""
    effort = "server-default" if options.reasoning_effort is None else options.reasoning_effort
    return f"{options.model} reasoning_effort={effort}"


@dataclass(frozen=True, slots=True)
class ChatMessage:
    role: str
    content: str


@dataclass(frozen=True, slots=True)
class TokenLogprob:
    token: str
    logprob: float


@dataclass(frozen=True, slots=True)
class WrittenToken:
    """One token of the reply as written, and the likeliest tokens at its position, itself among
    them when the server lists it."""

    token: str
    logprob: float
    top_logprobs: tuple[TokenLogprob, ...]


@dataclass(frozen=True, slots=True)
class ChatCompletion:
    content: str
    input_token_count: int
    output_token_count: int
    finish_reason: str | None
    """Why the server stopped writing: `stop` at the reply's own end, `length` at `max_tokens`.
    None when the server does not say, which some OpenAI-compatible servers do not."""
    written_tokens: tuple[WrittenToken, ...] = ()
    """Every token of the reply in order, when log probabilities were asked for and sent."""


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
    if options.reasoning_effort is not None:
        body["reasoning_effort"] = options.reasoning_effort
    if options.top_logprobs is not None:
        body["logprobs"] = True
        body["top_logprobs"] = options.top_logprobs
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
        written_tokens=_written_tokens(choice.get("logprobs")),
    )


def _written_tokens(logprobs: object) -> tuple[WrittenToken, ...]:
    """`choices[0].logprobs.content` as the OpenAI API shapes it, or nothing when any of it is
    absent or shaped otherwise: a partial list would misplace every token after the gap."""
    content = logprobs.get("content") if isinstance(logprobs, Mapping) else None
    if not isinstance(content, list):
        return ()
    written: list[WrittenToken] = []
    for entry in content:
        chosen = _token_logprob(entry)
        alternatives = (entry.get("top_logprobs") or []) if isinstance(entry, Mapping) else None
        if chosen is None or not isinstance(alternatives, list):
            return ()
        listed = [_token_logprob(alternative) for alternative in alternatives]
        top_logprobs = tuple(item for item in listed if item is not None)
        if len(top_logprobs) != len(listed):
            return ()
        written.append(WrittenToken(chosen.token, chosen.logprob, top_logprobs))
    return tuple(written)


def _token_logprob(entry: object) -> TokenLogprob | None:
    if not isinstance(entry, Mapping):
        return None
    token, logprob = entry.get("token"), entry.get("logprob")
    if not isinstance(token, str) or isinstance(logprob, bool):
        return None
    if not isinstance(logprob, int | float):
        return None
    return TokenLogprob(token=token, logprob=float(logprob))
