"""The parts that need no process: the catalog, the translation and the command line."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from agentknit_acp._cli import main
from agentknit_acp._harness_remote import install, profile
from agentknit_acp._models import load_models
from agentknit_acp._store import Transcript
from agentknit_acp._translate import translate


@pytest.fixture
def catalog(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "models.json"
    monkeypatch.setenv("AGENTKNIT_ACP_MODELS", str(path))
    return path


def test_without_a_file_the_built_in_models_are_used(catalog: Path) -> None:
    assert [model["id"] for model in load_models()][0] == "kimi-k3"


def test_the_users_file_replaces_the_built_in_models(catalog: Path) -> None:
    catalog.write_text('[{"id": "x", "endpoint": "http://localhost/v1"}]')
    (model,) = load_models()
    assert (model["name"], model["model"], model["schema"]) == ("x", "x", {})


@pytest.mark.parametrize(
    ("content", "reason"),
    [
        ("{", "invalid JSON"),
        ("[]", "non-empty array"),
        ('[{"endpoint": "e"}]', "'id' is required"),
        ('[{"id": "x"}]', "exactly one"),
        ('[{"id": "x", "endpoint": "e", "inference_db": "i"}]', "exactly one"),
        ('[{"id": "x", "endpoint": "e", "key": "k"}]', "unknown field 'key'"),
        ('[{"id": "x", "endpoint": "e"}, {"id": "x", "endpoint": "e"}]', "same 'id'"),
    ],
)
def test_a_wrong_file_is_an_error(
    catalog: Path, capsys: pytest.CaptureFixture[str], content: str, reason: str
) -> None:
    catalog.write_text(content)
    assert main(["models"]) == 1
    assert reason in capsys.readouterr().err


def test_an_edit_carries_its_diff() -> None:
    args = {"path": "a.py", "old_str": "x", "new_str": "y"}
    update = translate("tool_call", {"name": "str_replace", "args": args, "call_id": "c"})
    assert update is not None
    assert update["kind"] == "edit"
    assert update["content"] == [{"type": "diff", "path": "a.py", "oldText": "x", "newText": "y"}]


def test_a_failed_tool_is_reported_as_failed() -> None:
    data = {"name": "read_file", "result": "ERROR: no such file", "call_id": "c"}
    update = translate("tool_result", data)
    assert update is not None and update["status"] == "failed"


def test_a_transcript_joins_chunks_and_ignores_a_cut_record(tmp_path: Path) -> None:
    def chunk(kind: str, text: str) -> dict[str, Any]:
        return {"sessionUpdate": kind, "content": {"type": "text", "text": text}}

    transcript = Transcript(tmp_path)
    assert transcript.read() == []
    call = {"sessionUpdate": "tool_call", "toolCallId": "c"}
    thought, reply = "agent_thought_chunk", "agent_message_chunk"
    for update in (chunk(thought, "a"), chunk(thought, "b"), chunk(reply, "c"), call, call):
        transcript.add(update)
    transcript.add(chunk(reply, "d"))
    transcript.flush()
    with (tmp_path / "transcript.jsonl").open("a") as file:
        file.write('{"sessionUpdate": "tool_c')
    assert transcript.read() == [
        chunk(thought, "ab"),
        chunk(reply, "c"),
        call,
        call,
        chunk(reply, "d"),
    ]


def test_install_is_silent_when_nothing_changes(tmp_path: Path) -> None:
    path, changed = install("/bin/agentknit-acp", tmp_path)
    assert changed and json.loads(path.read_text()) == profile("/bin/agentknit-acp")
    assert install("/bin/agentknit-acp", tmp_path) == (path, False)
