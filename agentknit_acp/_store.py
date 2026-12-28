"""Sessions on disk: one directory each, with agentknit's files, our metadata and a transcript."""

from __future__ import annotations

import json
import os
import re
import threading
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TypedDict

_SESSION_ID = re.compile(r"[0-9a-f]{12}")


class Meta(TypedDict):
    """What the adapter must know about a session before agentknit opens it."""

    sessionId: str
    cwd: str
    title: str
    model: str
    updatedAt: str


def state_directory() -> Path:
    """Where the adapter keeps its sessions."""
    override = os.environ.get("AGENTKNIT_ACP_STATE")
    if override:
        return Path(override).expanduser()
    return Path.home() / ".local" / "share" / "agentknit-acp"


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")


class Store:
    """Reads and writes the session directories."""

    def __init__(self, root: Path | None = None) -> None:
        self._sessions = (root or state_directory()) / "sessions"
        self._lock = threading.Lock()

    def directory(self, session_id: str) -> Path:
        """Return a session's directory; an id that is not ours never becomes a path."""
        if not _SESSION_ID.fullmatch(session_id):
            raise KeyError(session_id)
        return self._sessions / session_id

    def create(self, cwd: str, model: str) -> Meta:
        """Register a new session, untitled until its first prompt."""
        meta = Meta(
            sessionId=uuid.uuid4().hex[:12], cwd=cwd, title="", model=model, updatedAt=_now()
        )
        # Transcripts hold whatever the agent read, so only their owner may open them.
        self.directory(meta["sessionId"]).mkdir(parents=True, mode=0o700)
        self._write(meta)
        return meta

    def get(self, session_id: str) -> Meta:
        """Return a session's metadata, or raise ``KeyError``."""
        try:
            meta: Meta = json.loads((self.directory(session_id) / "meta.json").read_text())
        except FileNotFoundError:
            raise KeyError(session_id) from None
        return meta

    def update(self, session_id: str, *, title: str = "", model: str = "") -> Meta:
        """Mark a session as just used; a title is only set once."""
        with self._lock:
            meta = self.get(session_id)
            meta["title"] = meta["title"] or title
            meta["model"] = model or meta["model"]
            meta["updatedAt"] = _now()
            self._write(meta)
        return meta

    def list(self) -> list[Meta]:
        """Return the sessions that were prompted at least once, latest first."""
        found = []
        for path in self._sessions.glob("*/meta.json"):
            try:
                found.append(self.get(path.parent.name))
            except (KeyError, ValueError):
                continue  # not one of ours, or damaged: the others stay listed
        prompted = [meta for meta in found if meta["title"]]
        return sorted(prompted, key=lambda meta: meta["updatedAt"], reverse=True)

    def _write(self, meta: Meta) -> None:
        path = self.directory(meta["sessionId"]) / "meta.json"
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(meta, indent=1))
        temporary.replace(path)


class Transcript:
    """What the client was shown, so that it can be shown again unchanged.

    agentknit's own files cannot serve: they hold what the model must see, without the reasoning or
    the text before a tool call, with notes nobody typed, and shortened by compaction.
    """

    def __init__(self, directory: Path) -> None:
        self._path = directory / "transcript.jsonl"
        self._chunk: dict[str, Any] | None = None

    def add(self, update: dict[str, Any]) -> None:
        """Append one update; consecutive chunks of one text become a single record."""
        if self._chunk and self._chunk["sessionUpdate"] == update["sessionUpdate"]:
            self._chunk["content"]["text"] += update["content"]["text"]
            return
        self.flush()
        if update["sessionUpdate"].endswith("_chunk"):
            self._chunk = {**update, "content": dict(update["content"])}
        else:
            self._append(update)

    def flush(self) -> None:
        """Write the text collected so far."""
        if self._chunk:
            self._append(self._chunk)
            self._chunk = None

    def read(self) -> list[dict[str, Any]]:
        """Return every complete record."""
        try:
            lines = self._path.read_text().split("\n")
        except FileNotFoundError:
            return []
        return [json.loads(line) for line in lines[:-1]]  # the last one is empty, or cut short

    def _append(self, update: dict[str, Any]) -> None:
        with self._path.open("a") as file:
            file.write(json.dumps(update) + "\n")
