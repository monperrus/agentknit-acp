"""Keep the protocol stream private: nothing else in the process may read or write it."""

from __future__ import annotations

import json
import os
import sys
import threading
from typing import IO, Any


class Channel:
    """JSON lines over the process's original stdin and stdout.

    agentknit prints notices, and the commands an agent runs inherit descriptors 0 and 1. Either
    would corrupt the stream, so the originals move to private descriptors, stdout becomes stderr
    and stdin becomes empty.
    """

    def __init__(self) -> None:
        self.reader: IO[str] = os.fdopen(os.dup(0), encoding="utf-8")
        self._writer = os.fdopen(os.dup(1), "w", encoding="utf-8")
        self._lock = threading.Lock()
        sys.stdout.flush()
        os.dup2(2, 1)
        null = os.open(os.devnull, os.O_RDONLY)
        os.dup2(null, 0)
        os.close(null)

    def send(self, message: dict[str, Any]) -> None:
        """Write one message; callable from any thread."""
        line = json.dumps(message) + "\n"
        with self._lock:
            self._writer.write(line)
            self._writer.flush()
