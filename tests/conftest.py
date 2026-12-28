"""A fake streaming model, and an ACP client for the real command."""

from __future__ import annotations

import json
import os
import queue
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest


def _last_prompt(messages: list[dict[str, Any]]) -> str:
    """Return what was typed last: agentknit adds notes, and merges unanswered prompts."""
    content = next(m for m in reversed(messages) if m["role"] == "user")["content"]
    lines = [line for line in content.split("\n") if line and not line.startswith("<")]
    return str(lines[-1])


class FakeModel:
    """Answers according to the last user prompt and records every request."""

    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        model = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args: Any) -> None:
                pass

            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                model.requests.append(body)
                model.answer(self, body)

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._server.daemon_threads = True
        self.url = f"http://127.0.0.1:{self._server.server_port}/v1"
        threading.Thread(target=self._server.serve_forever, daemon=True).start()

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()

    def answer(self, http: BaseHTTPRequestHandler, body: dict[str, Any]) -> None:
        last = body["messages"][-1]
        prompt = _last_prompt(body["messages"])
        if prompt.startswith("fail"):
            data = b'{"error": {"message": "the provider says no"}}'
            http.send_response(400)
            http.send_header("Content-Type", "application/json")
            http.send_header("Content-Length", str(len(data)))
            http.end_headers()
            http.wfile.write(data)
            return
        if prompt.startswith("limited"):
            http.send_response(429)
            http.send_header("Retry-After", "30")
            http.send_header("Content-Length", "0")
            http.end_headers()
            return
        if prompt.startswith("silent"):
            time.sleep(30)
            return
        http.send_response(200)
        http.send_header("Content-Type", "text/event-stream")
        http.end_headers()
        finish = "stop"
        if prompt.startswith("run ") and last["role"] == "user":
            command = prompt[4:].split("\n")[0]
            call = {
                "index": 0,
                "id": f"call_{len(self.requests)}",
                "type": "function",
                "function": {"name": "exec_shell", "arguments": json.dumps({"command": command})},
            }
            self._event(http, {"content": "\n\n"})  # as DeepSeek does
            self._event(http, {"content": "On it."} if "one" in command else {})
            self._event(http, {"tool_calls": [call]})
            finish = "tool_calls"
        elif prompt.startswith("slow"):
            for _ in range(300):
                try:
                    self._event(http, {"content": "tick "})
                except OSError:
                    return
                time.sleep(0.1)
        else:
            for piece in ("\n", "hello ", "from ", body["model"]):
                self._event(http, {"content": piece})
        self._event(http, {}, finish)
        http.wfile.write(b"data: [DONE]\n\n")

    @staticmethod
    def _event(http: BaseHTTPRequestHandler, delta: dict[str, Any], finish: str = "") -> None:
        chunk: dict[str, Any] = {
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish or None}]
        }
        if finish:
            chunk["usage"] = {
                "prompt_tokens": 10,
                "completion_tokens": 3,
                "total_tokens": 13,
                "prompt_tokens_details": {"cached_tokens": 0},
            }
        http.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
        http.wfile.flush()


class Client:
    """Speaks ACP to one ``agentknit-acp`` process."""

    def __init__(self, env: dict[str, str]) -> None:
        self.process = subprocess.Popen(
            [sys.executable, "-c", "from agentknit_acp._cli import main; main()"],
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        )
        self.updates: list[dict[str, Any]] = []
        self._answers: dict[int, queue.Queue[dict[str, Any]]] = {}
        self._next = 0
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self) -> None:
        assert self.process.stdout
        for line in self.process.stdout:
            message = json.loads(line)  # anything but JSON on stdout is a failure
            if "id" in message:
                self._answers[message["id"]].put(message)
            else:
                self.updates.append(message["params"])

    def _write(self, message: dict[str, Any]) -> None:
        assert self.process.stdin
        self.process.stdin.write(json.dumps({"jsonrpc": "2.0", **message}) + "\n")
        self.process.stdin.flush()

    def start(self, method: str, **params: Any) -> Callable[[], dict[str, Any]]:
        """Send a request; the returned function waits for its answer."""
        self._next += 1
        answers = self._answers[self._next] = queue.Queue()
        self._write({"id": self._next, "method": method, "params": params})
        return lambda: answers.get(timeout=20)

    def call(self, method: str, **params: Any) -> dict[str, Any]:
        """Send a request and return its result."""
        answer = self.start(method, **params)()
        assert "error" not in answer, answer
        return dict(answer["result"])

    def notify(self, method: str, **params: Any) -> None:
        self._write({"method": method, "params": params})

    def new(self, cwd: Path) -> str:
        return str(self.call("session/new", cwd=str(cwd), mcpServers=[])["sessionId"])

    def start_prompt(self, session_id: str, text: str) -> Callable[[], dict[str, Any]]:
        blocks = [{"type": "text", "text": text}]
        return self.start("session/prompt", sessionId=session_id, prompt=blocks)

    def prompt(self, session_id: str, text: str) -> str:
        """Run one turn and return the text it streamed."""
        before = len(self.updates)
        answer = self.start_prompt(session_id, text)()
        assert answer.get("result") == {"stopReason": "end_turn"}, answer
        return self.text(session_id, before)

    def of(self, session_id: str, kind: str, since: int = 0) -> list[dict[str, Any]]:
        updates = [u["update"] for u in self.updates[since:] if u["sessionId"] == session_id]
        return [u for u in updates if u["sessionUpdate"] == kind]

    def text(self, session_id: str, since: int = 0) -> str:
        chunks = self.of(session_id, "agent_message_chunk", since)
        return "".join(u["content"]["text"] for u in chunks)

    def wait_for(self, session_id: str, kind: str) -> None:
        deadline = time.monotonic() + 20
        while not self.of(session_id, kind):
            assert time.monotonic() < deadline, f"no {kind}"
            time.sleep(0.02)

    def close(self) -> None:
        assert self.process.stdin
        self.process.stdin.close()
        self.process.wait(timeout=20)


@pytest.fixture
def model() -> Iterator[FakeModel]:
    fake = FakeModel()
    yield fake
    fake.close()


@pytest.fixture
def env(tmp_path: Path, model: FakeModel) -> dict[str, str]:
    """An environment that reads nothing of the developer's machine."""
    home = tmp_path / "home"
    home.mkdir()
    catalog = [
        {"id": name, "endpoint": model.url, "schema": {"key_env": key, **_SCHEMA}}
        for name, key in (("alpha", "FAKE_KEY"), ("beta", "FAKE_KEY"), ("keyless", "NO_SUCH_KEY"))
    ]
    (home / "models.json").write_text(json.dumps(catalog))
    return {
        "PATH": os.environ["PATH"],
        "HOME": str(home),
        "AGENTKNIT_ACP_MODELS": str(home / "models.json"),
        "FAKE_KEY": "not-a-key",
    }


_SCHEMA = {"provider_api_support": {"streaming": {"supported": True}}}


@pytest.fixture
def connect(env: dict[str, str]) -> Iterator[Callable[[], Client]]:
    clients: list[Client] = []

    def start() -> Client:
        clients.append(Client(env))
        return clients[-1]

    yield start
    for client in clients:
        if client.process.poll() is None:
            client.close()


@pytest.fixture
def client(connect: Callable[[], Client]) -> Client:
    return connect()


@pytest.fixture
def project(tmp_path: Path) -> Path:
    path = tmp_path / "project"
    path.mkdir()
    return path
