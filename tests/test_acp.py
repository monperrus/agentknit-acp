"""The protocol, end to end: the real command, real worker processes and a fake model."""

from __future__ import annotations

import os
import signal
import subprocess
import time
from collections.abc import Callable
from pathlib import Path

import pytest
from conftest import Client, FakeModel


def _children(pid: int) -> list[int]:
    out = subprocess.run(["pgrep", "-P", str(pid)], capture_output=True, text=True).stdout
    return [int(child) for child in out.split()]


def test_initialize_announces_what_is_implemented(client: Client) -> None:
    result = client.call("initialize", protocolVersion=1)
    assert result["protocolVersion"] == 1
    assert result["agentCapabilities"]["loadSession"] is True
    assert set(result["agentCapabilities"]["sessionCapabilities"]) == {"list", "resume", "close"}


def test_a_turn_streams_its_reply(client: Client, project: Path) -> None:
    session = client.new(project)
    assert client.prompt(session, "hi") == "\nhello from alpha"
    assert len(client.of(session, "agent_message_chunk")) == 4


def test_tools_run_in_the_directory_of_their_own_session(client: Client, tmp_path: Path) -> None:
    sessions = {}
    for name in ("one", "two"):
        (tmp_path / name).mkdir()
        sessions[name] = client.new(tmp_path / name)
    turns = [client.start_prompt(s, "run sleep 0.3; pwd") for s in sessions.values()]
    assert [turn()["result"]["stopReason"] for turn in turns] == ["end_turn", "end_turn"]
    for name, session in sessions.items():
        (call,) = client.of(session, "tool_call")
        (result,) = client.of(session, "tool_call_update")
        assert call["kind"] == "execute"
        assert call["toolCallId"] == result["toolCallId"]
        assert result["status"] == "completed"
        assert str(tmp_path / name) in result["rawOutput"]


def test_a_command_can_neither_read_nor_write_the_protocol(client: Client, project: Path) -> None:
    session = client.new(project)
    # Would swallow the next request, or print between two messages.
    client.prompt(session, "run cat; echo noise > /proc/$PPID/fd/1")
    assert client.prompt(session, "still there?") == "\nhello from alpha"


def test_a_project_cannot_shadow_the_modules_of_the_worker(client: Client, project: Path) -> None:
    (project / "agentknit.py").write_text("raise SystemExit('shadowed')")
    assert client.prompt(client.new(project), "hi") == "\nhello from alpha"


def test_cancel_stops_a_reply_mid_stream(client: Client, project: Path) -> None:
    session = client.new(project)
    turn = client.start_prompt(session, "slow")
    client.wait_for(session, "agent_message_chunk")
    started = time.monotonic()
    client.notify("session/cancel", sessionId=session)
    assert turn()["result"] == {"stopReason": "cancelled"}
    assert time.monotonic() - started < 5
    assert client.prompt(session, "hi") == "\nhello from alpha"


def test_cancel_stops_a_running_command_of_that_session_only(client: Client, project: Path) -> None:
    stopped, other = client.new(project), client.new(project)
    turn = client.start_prompt(stopped, "run sleep 60")
    unaffected = client.start_prompt(other, "run sleep 2; echo survived")
    client.wait_for(other, "tool_call")
    client.wait_for(stopped, "tool_call")  # announced just before the command starts
    client.notify("session/cancel", sessionId=stopped)
    assert turn()["result"] == {"stopReason": "cancelled"}
    assert unaffected()["result"] == {"stopReason": "end_turn"}
    assert "survived" in client.of(other, "tool_call_update")[0]["rawOutput"]


def test_a_rate_limit_is_shown_and_can_be_cancelled(client: Client, project: Path) -> None:
    client.call("initialize", protocolVersion=1, clientCapabilities={"session": {"notices": {}}})
    session = client.new(project)
    turn = client.start_prompt(session, "limited")
    client.wait_for(session, "notice")
    assert "waiting 30 s" in client.of(session, "notice")[0]["title"]
    started = time.monotonic()
    client.notify("session/cancel", sessionId=session)
    assert turn()["result"] == {"stopReason": "cancelled"}
    assert time.monotonic() - started < 5


def test_cancel_does_not_wait_for_a_silent_provider(
    client: Client, model: FakeModel, project: Path
) -> None:
    session = client.new(project)
    turn = client.start_prompt(session, "silent")
    while not model.requests:
        time.sleep(0.02)
    client.notify("session/cancel", sessionId=session)
    assert turn()["result"] == {"stopReason": "cancelled"}
    assert client.prompt(session, "hi") == "\nhello from alpha"


def test_cancel_right_behind_the_prompt_is_not_lost(client: Client, project: Path) -> None:
    session = client.new(project)
    turn = client.start_prompt(session, "slow")
    client.notify("session/cancel", sessionId=session)
    assert turn()["result"] == {"stopReason": "cancelled"}


def test_a_provider_error_fails_the_turn_and_not_the_session(client: Client, project: Path) -> None:
    session = client.new(project)
    answer = client.start_prompt(session, "fail")()
    assert "400" in answer["error"]["message"] or "says no" in answer["error"]["message"]
    assert client.prompt(session, "hi") == "\nhello from alpha"


def test_a_missing_key_is_reported(client: Client, project: Path) -> None:
    session = client.new(project)
    config = {"sessionId": session, "configId": "model"}
    client.call("session/set_config_option", **config, value="keyless")
    assert "NO_SUCH_KEY" in client.start_prompt(session, "hi")()["error"]["message"]
    client.call("session/set_config_option", **config, value="alpha")
    assert client.prompt(session, "hi") == "\nhello from alpha"


def test_a_dead_worker_fails_the_turn_and_the_next_one_works(client: Client, project: Path) -> None:
    session = client.new(project)
    client.prompt(session, "remember this")
    turn = client.start_prompt(session, "slow")
    time.sleep(0.5)
    (worker,) = _children(client.process.pid)
    os.kill(worker, signal.SIGKILL)
    assert "ended unexpectedly" in turn()["error"]["message"]
    assert client.prompt(session, "hi") == "\nhello from alpha"


def test_a_second_prompt_during_a_turn_is_refused(client: Client, project: Path) -> None:
    session = client.new(project)
    turn = client.start_prompt(session, "slow")
    assert "already running" in client.start_prompt(session, "hi")()["error"]["message"]
    client.notify("session/cancel", sessionId=session)
    turn()


def test_a_session_survives_a_restart(
    connect: Callable[[], Client], model: FakeModel, project: Path
) -> None:
    first = connect()
    session, unused = first.new(project), first.new(project)
    first.prompt(session, "run echo one")
    first.call("session/close", sessionId=session)  # opened three times in all
    first.prompt(session, "second question")
    streamed = first.text(session)
    first.close()

    second = connect()
    (listed,) = second.call("session/list")["sessions"]
    assert listed["sessionId"] == session != unused
    assert (listed["cwd"], listed["title"]) == (str(project), "run echo one")

    second.call("session/load", sessionId=session, cwd=str(project), mcpServers=[])
    asked = [u["content"]["text"] for u in second.of(session, "user_message_chunk")]
    assert asked == ["run echo one", "second question"]
    assert second.text(session) == streamed == "\n\nOn it." + "\nhello from alpha" * 2
    assert second.of(session, "tool_call")[0]["rawInput"] == {"command": "echo one"}
    assert "one" in second.of(session, "tool_call_update")[0]["rawOutput"]

    assert _children(second.process.pid) == []

    second.prompt(session, "third question")
    sent = model.requests[-1]["messages"]
    users = [m["content"].split("\n")[0] for m in sent if m["role"] == "user"]
    assert users == ["run echo one", "second question", "third question"]
    assert [m["role"] for m in sent].count("system") == 1


def test_resume_does_not_replay(connect: Callable[[], Client], project: Path) -> None:
    first = connect()
    session = first.new(project)
    first.prompt(session, "hi")
    first.close()
    second = connect()
    second.call("session/resume", sessionId=session, cwd=str(project), mcpServers=[])
    assert second.updates == []
    assert second.prompt(session, "again") == "\nhello from alpha"


def test_the_conversation_follows_a_model_change_there_and_back(
    connect: Callable[[], Client], model: FakeModel, project: Path
) -> None:
    client = connect()
    session = client.new(project)
    for number, name in enumerate(("alpha", "beta", "alpha")):
        result = client.call(
            "session/set_config_option", sessionId=session, configId="model", value=name
        )
        assert result["configOptions"][0]["currentValue"] == name
        assert client.prompt(session, f"question {number}") == f"\nhello from {name}"
    sent = model.requests[-1]["messages"]
    users = [m["content"].split("\n")[0] for m in sent if m["role"] == "user"]
    assert users == ["question 0", "question 1", "question 2"]


def test_closing_ends_the_worker_and_the_session_can_be_reopened(
    client: Client, project: Path
) -> None:
    session = client.new(project)
    client.prompt(session, "hi")
    assert len(_children(client.process.pid)) == 1
    client.call("session/close", sessionId=session)
    assert _children(client.process.pid) == []
    assert client.prompt(session, "hi") == "\nhello from alpha"


def test_the_end_of_the_client_ends_every_process(client: Client, project: Path) -> None:
    session = client.new(project)
    client.start_prompt(session, "slow")
    client.wait_for(session, "agent_message_chunk")
    (worker,) = _children(client.process.pid)
    client.close()
    assert not Path(f"/proc/{worker}").exists()


@pytest.mark.parametrize("session_id", ["000000000000", "../../etc", ""])
def test_an_unknown_session_is_refused(client: Client, session_id: str) -> None:
    for method in ("session/load", "session/resume", "session/prompt", "session/close"):
        error = client.start(method, sessionId=session_id, cwd="/")()["error"]
        assert "session not found" in error["message"]


def test_bad_requests_are_answered(client: Client, project: Path) -> None:
    session = client.new(project)
    assert client.start("no/such")()["error"]["code"] == -32601
    assert "cwd" in client.start("session/new", cwd="relative")()["error"]["message"]
    assert "no text" in client.start_prompt(session, "  ")()["error"]["message"]
    bad = client.start("session/set_config_option", sessionId=session, configId="model", value="x")
    assert "unknown model" in bad()["error"]["message"]
