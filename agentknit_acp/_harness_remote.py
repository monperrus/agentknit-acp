"""Register agentknit in Harness Remote, as a harness installed outside its repository.

The file format is described in Harness Remote's REFERENCE.md, "Add an ACP harness that Harness
Remote does not ship" (needs a version later than 3.12.0).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def profile(command: str) -> dict[str, Any]:
    """Return the Harness Remote profile that starts *command*."""
    return {
        "schemaVersion": 1,
        "id": "agentknit",
        "label": "agentknit",
        "command": command,
        "args": [],
        "detectCommands": ["agentknit-acp"],
        # After every harness Harness Remote ships: installing this never changes the primary one.
        "launchPriority": 95,
        # agentknit has no permission prompts: a tool call runs as soon as the model asks for it.
        "permissionMode": "allow",
        "lifecycleContract": {
            "sessionAuthority": "native-harness",
            "create": "native-session",
            "resume": "native-session-when-supported",
            "stop": "native-abort",
            "reconnect": "daemon-reconciliation",
        },
        "sessionContract": {
            "authority": "native-harness",
            "discovery": "native-list",
            "transcript": "session-load",
            "externalWriterObservation": "unverified",
            "continuation": "session-load",
            "writerOwnership": "adapter-defined",
            "stop": "owned-session-native-cancel",
        },
        "capabilities": {
            "sessions": True,
            "prompt": True,
            "abort": True,
            "streaming": True,
            "models": True,
        },
    }


def install(command: str, state_directory: Path) -> tuple[Path, bool]:
    """Write the profile; return its path and whether the file changed."""
    path = state_directory / "acp-providers" / "agentknit.json"
    content = json.dumps(profile(command), indent=2) + "\n"
    if path.exists() and path.read_text() == content:
        return path, False
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)
    return path, True
