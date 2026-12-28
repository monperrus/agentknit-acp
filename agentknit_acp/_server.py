"""The ACP side: JSON-RPC over stdio, handing each session to its own worker process."""

from __future__ import annotations

import importlib.metadata
import itertools
import json
import os
import re
import subprocess
import sys
import threading
import traceback
from collections.abc import Callable
from typing import Any

from ._models import Model
from ._stdio import Channel
from ._store import Meta, Store, Transcript

_INVALID_PARAMS = -32602
_METHOD_NOT_FOUND = -32601
_INTERNAL_ERROR = -32603

# Called with (result, None) or (None, error message).
_Done = Callable[[dict[str, Any] | None, str | None], None]


class _RequestError(Exception):
    def __init__(self, message: str, code: int = _INVALID_PARAMS) -> None:
        super().__init__(message)
        self.code = code


class _WorkerProcess:
    """One session's process. Every request gets exactly one answer, even if the process dies."""

    def __init__(self, cwd: str, on_update: Callable[[dict[str, Any]], None]) -> None:
        # -P: a project's own json.py or agentknit.py must not be imported instead of the real one.
        self._process = subprocess.Popen(
            [sys.executable, "-P", "-m", "agentknit_acp._worker"],
            cwd=cwd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            encoding="utf-8",
        )
        self._on_update = on_update
        self._ids = itertools.count()
        self._pending: dict[int, _Done] = {}
        self._ended = False
        self.usable = True
        self._lock = threading.Lock()
        threading.Thread(target=self._read, daemon=True).start()

    def request(self, op: str, done: _Done, **params: Any) -> None:
        with self._lock:
            ended = self._ended
            if not ended:
                request_id = next(self._ids)
                self._pending[request_id] = done
                self._write({"id": request_id, "op": op, **params})
        if ended:
            done(None, "the agent process ended")

    def cancel(self) -> None:
        with self._lock:
            self._write({"op": "cancel"})

    def close(self) -> None:
        """End the process and wait for it, so that it releases the session's files."""
        assert self._process.stdin
        with self._lock:
            try:
                self._process.stdin.close()
            except OSError:
                pass
        try:
            self._process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self._process.kill()
            self._process.wait()

    def _write(self, message: dict[str, Any]) -> None:
        assert self._process.stdin
        try:
            self._process.stdin.write(json.dumps(message) + "\n")
            self._process.stdin.flush()
        except (OSError, ValueError):
            pass  # the process ended: _read answers whatever is pending

    def _read(self) -> None:
        assert self._process.stdout
        for line in self._process.stdout:
            message = json.loads(line)
            if "update" in message:
                self._on_update(message["update"])
                continue
            with self._lock:
                done = self._pending.pop(message["id"])
            done(message.get("result"), message.get("error"))
        code = self._process.wait()
        with self._lock:
            self._ended = True
            self.usable = False
            pending, self._pending = list(self._pending.values()), {}
        for done in pending:
            done(None, f"the agent process ended unexpectedly (exit code {code})")


class Server:
    """Dispatches ACP requests."""

    def __init__(self, channel: Channel, store: Store, models: list[Model]) -> None:
        self._channel = channel
        self._store = store
        self._models = models
        self._workers: dict[str, _WorkerProcess] = {}
        self._transcripts: dict[str, Transcript] = {}
        self._busy: set[str] = set()
        self._notices = False
        self._methods: dict[str, Callable[[Any, dict[str, Any]], None]] = {
            "initialize": self._initialize,
            "authenticate": lambda request_id, _: self._respond(request_id, {}),
            "session/new": self._new,
            "session/list": self._list,
            "session/load": self._load,
            "session/resume": self._resume,
            "session/close": self._close,
            "session/prompt": self._prompt,
            "session/set_config_option": self._set_config_option,
        }

    def serve(self) -> None:
        """Answer until the client closes the stream."""
        for line in self._channel.reader:
            try:
                message = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(message, dict) and isinstance(message.get("method"), str):
                self._dispatch(message)
        for worker in self._workers.values():
            worker.close()

    def _dispatch(self, message: dict[str, Any]) -> None:
        method, request_id = message["method"], message.get("id")
        params = message.get("params") or {}
        if request_id is None:
            worker = self._workers.get(str(params.get("sessionId")))
            if method == "session/cancel" and worker:
                worker.cancel()
            return
        try:
            handler = self._methods.get(method)
            if handler is None:
                raise _RequestError(f"method not found: {method}", _METHOD_NOT_FOUND)
            handler(request_id, params)
        except _RequestError as exc:
            self._fail(request_id, str(exc), exc.code)
        except Exception as exc:
            traceback.print_exc(file=sys.stderr)
            self._fail(request_id, str(exc) or type(exc).__name__)

    # -- requests ----------------------------------------------------------

    def _initialize(self, request_id: Any, params: dict[str, Any]) -> None:
        # Not in every ACP version: only for a client that says it shows them.
        capabilities = params.get("clientCapabilities") or {}
        self._notices = "notices" in (capabilities.get("session") or {})
        self._respond(
            request_id,
            {
                "protocolVersion": 1,
                "agentInfo": {
                    "name": "agentknit-acp",
                    "title": "agentknit",
                    "version": importlib.metadata.version("agentknit-acp"),
                },
                "agentCapabilities": {
                    "loadSession": True,
                    "promptCapabilities": {"image": False, "audio": False},
                    "sessionCapabilities": {"list": {}, "resume": {}, "close": {}},
                },
                "authMethods": [],
            },
        )

    def _new(self, request_id: Any, params: dict[str, Any]) -> None:
        cwd = params.get("cwd")
        if not isinstance(cwd, str) or not os.path.isabs(cwd) or not os.path.isdir(cwd):
            raise _RequestError(f"cwd must be an existing absolute directory: {cwd!r}")
        # The process starts with the first prompt: clients open sessions just to read the models.
        meta = self._store.create(cwd, self._models[0]["id"])
        self._respond(request_id, {"sessionId": meta["sessionId"], **self._config(meta)})

    def _list(self, request_id: Any, params: dict[str, Any]) -> None:
        sessions = [
            {key: meta[key] for key in ("sessionId", "cwd", "title", "updatedAt")}
            for meta in self._store.list()
            if params.get("cwd") in (None, meta["cwd"])
        ]
        self._respond(request_id, {"sessions": sessions})

    def _load(self, request_id: Any, params: dict[str, Any]) -> None:
        meta = self._idle(params)
        for update in self._transcript(meta["sessionId"]).read():
            self._update(meta["sessionId"], update)
        self._respond(request_id, self._config(meta))

    def _resume(self, request_id: Any, params: dict[str, Any]) -> None:
        self._respond(request_id, self._config(self._meta(params)))

    def _close(self, request_id: Any, params: dict[str, Any]) -> None:
        self._stop(self._meta(params)["sessionId"])
        self._respond(request_id, {})

    def _prompt(self, request_id: Any, params: dict[str, Any]) -> None:
        session_id = self._idle(params)["sessionId"]
        text = _prompt_text(params.get("prompt"))
        if not text:
            raise _RequestError("the prompt has no text")
        meta = self._store.update(session_id, title=re.sub(r"\s+", " ", text)[:80])

        def done(result: dict[str, Any] | None, error: str | None) -> None:
            transcript.flush()
            self._store.update(session_id)
            self._busy.discard(session_id)
            if error is None:
                self._respond(request_id, result or {})
            else:
                self._fail(request_id, error)

        worker = self._worker(meta)
        self._busy.add(session_id)
        transcript = self._transcript(session_id)
        transcript.add(
            {"sessionUpdate": "user_message_chunk", "content": {"type": "text", "text": text}}
        )
        transcript.flush()
        worker.request("prompt", done, text=text)

    def _set_config_option(self, request_id: Any, params: dict[str, Any]) -> None:
        meta = self._idle(params)
        if params.get("configId") != "model":
            raise _RequestError(f"unknown config option: {params.get('configId')!r}")
        value = params.get("value")
        if value not in [model["id"] for model in self._models]:
            raise _RequestError(f"unknown model: {value!r}")
        if value != meta["model"]:
            # The next prompt reopens the conversation with the new model.
            self._stop(meta["sessionId"])
            meta = self._store.update(meta["sessionId"], model=value)
        self._respond(request_id, self._config(meta))

    # -- helpers -----------------------------------------------------------

    def _meta(self, params: dict[str, Any]) -> Meta:
        session_id = str(params.get("sessionId"))
        try:
            return self._store.get(session_id)
        except KeyError:
            raise _RequestError(f"session not found: {session_id}") from None

    def _idle(self, params: dict[str, Any]) -> Meta:
        meta = self._meta(params)
        if meta["sessionId"] in self._busy:
            raise _RequestError("a turn is already running in this session")
        return meta

    def _model(self, meta: Meta) -> Model:
        """The session's model, or the default once the catalog no longer has it."""
        return next((m for m in self._models if m["id"] == meta["model"]), self._models[0])

    def _config(self, meta: Meta) -> dict[str, Any]:
        option = {
            "id": "model",
            "name": "Model",
            "category": "model",
            "type": "select",
            "currentValue": self._model(meta)["id"],
            "options": [{"value": model["id"], "name": model["name"]} for model in self._models],
        }
        return {"configOptions": [option]}

    def _worker(self, meta: Meta) -> _WorkerProcess:
        session_id = meta["sessionId"]
        worker = self._workers.get(session_id)
        if worker and worker.usable:
            return worker
        self._stop(session_id)
        if not os.path.isdir(meta["cwd"]):
            raise _RequestError(f"the session's directory is missing: {meta['cwd']}")

        transcript = self._transcript(session_id)

        def on_update(update: dict[str, Any]) -> None:
            if update["sessionUpdate"] != "notice":
                transcript.add(update)
            elif not self._notices:
                return
            self._update(session_id, update)

        def opened(result: dict[str, Any] | None, error: str | None) -> None:
            # The worker answers what is already queued with this error; the next request retries.
            if error is not None:
                process.usable = False

        process = self._workers[session_id] = _WorkerProcess(meta["cwd"], on_update)
        process.request(
            "open",
            opened,
            session_id=session_id,
            directory=str(self._store.directory(session_id)),
            model=self._model(meta),
        )
        return process

    def _transcript(self, session_id: str) -> Transcript:
        return self._transcripts.setdefault(
            session_id, Transcript(self._store.directory(session_id))
        )

    def _update(self, session_id: str, update: dict[str, Any]) -> None:
        self._channel.send(
            {
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {"sessionId": session_id, "update": update},
            }
        )

    def _stop(self, session_id: str) -> None:
        worker = self._workers.pop(session_id, None)
        if worker:
            worker.close()

    def _respond(self, request_id: Any, result: dict[str, Any]) -> None:
        self._channel.send({"jsonrpc": "2.0", "id": request_id, "result": result})

    def _fail(self, request_id: Any, message: str, code: int = _INTERNAL_ERROR) -> None:
        self._channel.send(
            {"jsonrpc": "2.0", "id": request_id, "error": {"code": code, "message": message}}
        )


def _prompt_text(blocks: Any) -> str:
    parts = []
    for block in blocks if isinstance(blocks, list) else []:
        if block.get("type") == "text":
            parts.append(str(block.get("text", "")))
        elif block.get("type") == "resource_link":
            parts.append(f"[{block.get('name') or 'file'}]({block.get('uri')})")
    return "\n".join(parts).strip()
