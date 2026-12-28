"""The process that runs one session.

agentknit resolves relative paths, project instructions and shell commands against the process's
working directory, and cancelling a turn kills the process's current command. Both are global, so
two sessions cannot share a process.

Requests are ``{"id", "op", ...}`` lines, answered by ``{"id", "result"}`` or ``{"id", "error"}``;
``{"update"}`` lines carry what happens in between.
"""

from __future__ import annotations

import json
import os
import queue
import signal
import sys
import threading
import time
import traceback
from pathlib import Path
from types import FrameType
from typing import Any

import agentknit
import agentknit.openai_compat

from ._models import Model
from ._stdio import Channel
from ._translate import translate

_PROVIDER_CLIENT = Path(agentknit.openai_compat.__file__)


def _specification(model: Model) -> dict[str, Any]:
    if model["inference_db"]:
        schema = agentknit.load_specification(model["model"], inference_db=model["inference_db"])
    else:
        schema = agentknit.load_specification(model["model"], model["endpoint"])
    return {**schema, "display_name": model["name"], **model["schema"]}


class _Worker:
    def __init__(self, channel: Channel) -> None:
        self._channel = channel
        self._schema: dict[str, Any] = {}
        self._session: Any = None
        self._turn: agentknit.CancelToken | None = None
        self._open_error = "the session is not open"

    def open(self, session_id: str, directory: str, model: Model) -> dict[str, Any]:
        try:
            self._start(session_id, directory, model)
        except Exception as exc:
            # The requests already queued behind this one get the reason too.
            self._open_error = str(exc) or type(exc).__name__
            raise
        return {}

    def _start(self, session_id: str, directory: str, model: Model) -> None:
        self._schema = _specification(model)
        # A session without files yet starts fresh under the given id.
        self._session = agentknit.init_session(
            self._schema,
            non_interactive=True,
            resumed_from=session_id,
            session_dir=directory,
            on_event=self._on_event,
            # A provider that reports no cache accounting must be declared as such.
            strict_cache_proof=bool(model["schema"].get("strict_cache_proof", True)),
        )
        # agentknit journals its system prompt at every open and replays them all on resume. The
        # system messages it adds on purpose, to reveal deferred tools, carry "tools".
        messages = self._session["messages"]
        messages[1:] = [m for m in messages[1:] if m["role"] != "system" or "tools" in m]

    def prompt(self, text: str, cancel: agentknit.CancelToken) -> dict[str, Any]:
        if self._session is None:
            raise RuntimeError(self._open_error)
        self._turn = cancel
        try:
            client = agentknit.create_client(self._schema)
            result = agentknit.run_turn(
                client, self._schema["model"], self._session, text, cancel=cancel
            )
        except KeyboardInterrupt:
            return {"stopReason": "cancelled"}
        finally:
            self._turn = None
        if cancel.cancelled:
            return {"stopReason": "cancelled"}
        if result.error:
            raise RuntimeError(result.error)
        return {"stopReason": "end_turn"}

    def cancel(self, turn: agentknit.CancelToken) -> None:
        """Stop a turn, from another thread, until it has ended."""
        turn.cancel()
        while turn is self._turn:
            # Kills the running command, which may have started since the last time. Otherwise
            # agentknit only looks at the token between two steps, hence the signal.
            turn.cancel()
            signal.pthread_kill(threading.main_thread().ident or 0, signal.SIGUSR1)
            time.sleep(0.2)

    def interrupt(self, signum: int, frame: FrameType | None) -> None:
        """Leave a wait for the provider: a reply, its next piece, or the end of a rate limit.

        Anywhere else the interruption could cut a journal record in half, so the turn goes on to
        its next check of the token.
        """
        if self._turn is None or not self._turn.cancelled:
            return
        while frame:
            path = Path(frame.f_code.co_filename)
            if path == _PROVIDER_CLIENT:
                raise KeyboardInterrupt
            if path.parent == _PROVIDER_CLIENT.parent or path == Path(__file__):
                return
            frame = frame.f_back

    def _on_event(self, event: str, data: dict[str, Any]) -> None:
        update = translate(event, data)
        if update:
            self._channel.send({"update": update})


def main() -> None:
    """Answer requests in order until stdin closes; ``cancel`` is acted on at once."""
    channel = Channel()
    worker = _Worker(channel)
    requests: queue.SimpleQueue[dict[str, Any]] = queue.SimpleQueue()

    def read() -> None:
        current: agentknit.CancelToken | None = None
        for line in channel.reader:
            request = json.loads(line)
            if request["op"] == "cancel":
                if current:
                    threading.Thread(target=worker.cancel, args=(current,), daemon=True).start()
                continue
            if request["op"] == "prompt":
                # Created here, so that a cancel right behind the prompt is not lost.
                current = request["cancel"] = agentknit.CancelToken()
            requests.put(request)
        if current:
            current.cancel()  # also kills the command the turn is running
        # The journal is written before each step, so there is nothing to save.
        os._exit(0)

    signal.signal(signal.SIGUSR1, worker.interrupt)
    threading.Thread(target=read, daemon=True).start()
    while True:
        request = requests.get()
        request_id, op = request.pop("id"), request.pop("op")
        try:
            result = getattr(worker, op)(**request)
        except Exception as exc:
            traceback.print_exc(file=sys.stderr)
            channel.send({"id": request_id, "error": str(exc) or type(exc).__name__})
        else:
            channel.send({"id": request_id, "result": result})


if __name__ == "__main__":
    main()
