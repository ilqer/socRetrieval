"""A served model's endpoint for the suite: a real HTTP server on the loopback address answering as
an OpenAI-compatible `/v1/chat/completions` would, so the request, the timeout and the reading of
the reply all run for real. It answers what it is told to and keeps every request it was sent."""

from __future__ import annotations

import json
import threading
from collections.abc import Mapping
from http.server import BaseHTTPRequestHandler, HTTPServer

REPLY = json.dumps(
    {
        "classification": "benign",
        "confidence": 0.4,
        "cited_event_ids": [],
        "answer_set": [],
        "rationale": "nothing here answers it",
        "has_abstained": True,
    }
)


def completion_saying(
    content: str,
    *,
    prompt_tokens: int = 321,
    completion_tokens: int = 45,
    finish_reason: str = "stop",
) -> dict[str, object]:
    return {
        "model": "qwen3-8b",
        "choices": [
            {"message": {"role": "assistant", "content": content}, "finish_reason": finish_reason}
        ],
        "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens},
    }


class CompletionServer:
    """Answers each POST with the next of `replies_in_turn`, or with `completion` once they are
    spent, and keeps what it was sent."""

    def __init__(self) -> None:
        self.completion: Mapping[str, object] = completion_saying(REPLY)
        self.replies_in_turn: list[Mapping[str, object]] = []
        self.requests: list[dict[str, object]] = []
        self.status = 200
        self.raw_response: bytes | None = None
        """Written in place of an answer before the connection is closed, when set: a server
        that dies partway through replying."""
        server = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802 - the name http.server calls
                length = int(self.headers["Content-Length"])
                server.requests.append(
                    {"path": self.path, "body": json.loads(self.rfile.read(length))}
                )
                if server.raw_response is not None:
                    self.wfile.write(server.raw_response)
                    return
                completion = (
                    server.replies_in_turn.pop(0) if server.replies_in_turn else server.completion
                )
                body = json.dumps(completion).encode("utf-8")
                self.send_response(server.status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *_arguments: object) -> None:
                """Silent: the suite's output is the suite's."""

        self._http = HTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self._http.server_address[1]}"
        self._thread = threading.Thread(
            target=self._http.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
        )
        self._thread.start()

    def request_bodies(self) -> list[dict[str, object]]:
        bodies = [request["body"] for request in self.requests]
        assert all(isinstance(body, dict) for body in bodies)
        return [body for body in bodies if isinstance(body, dict)]

    def close(self) -> None:
        self._http.shutdown()
        self._http.server_close()
