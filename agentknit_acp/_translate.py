"""Translate agentknit events into ACP ``session/update`` payloads."""

from __future__ import annotations

from typing import Any

Update = dict[str, Any]

_KINDS = {
    "read_file": "read",
    "write_file": "edit",
    "str_replace": "edit",
    "exec_shell": "execute",
    "nohup": "execute",
}
_MAX_OUTPUT = 10_000


def _chunk(kind: str, text: str) -> Update:
    return {"sessionUpdate": kind, "content": {"type": "text", "text": text}}


def _diff(name: str, args: dict[str, Any]) -> list[dict[str, Any]]:
    if name == "str_replace":
        old, new = args.get("old_str"), args.get("new_str")
    elif name == "write_file":
        old, new = None, args.get("content")
    else:
        return []
    if not isinstance(args.get("path"), str) or not isinstance(new, str):
        return []
    return [{"type": "diff", "path": args["path"], "oldText": old, "newText": new}]


def _title(name: str, args: dict[str, Any]) -> str:
    subject = args.get("command") or args.get("path")
    return f"{name}: {subject}"[:200] if isinstance(subject, str) else name


def _tool_call(call_id: str, name: str, args: dict[str, Any]) -> Update:
    update: Update = {
        "sessionUpdate": "tool_call",
        "toolCallId": call_id,
        "title": _title(name, args),
        "kind": _KINDS.get(name, "other"),
        "status": "in_progress",
        "rawInput": args,
        "_meta": {"toolName": name},
    }
    diff = _diff(name, args)
    if diff:
        update["content"] = diff
    return update


def _tool_result(call_id: str, result: str) -> Update:
    text = result[:_MAX_OUTPUT]
    return {
        "sessionUpdate": "tool_call_update",
        "toolCallId": call_id,
        "status": "failed" if result.startswith("ERROR") else "completed",
        "rawOutput": text,
    }


def translate(event: str, data: dict[str, Any]) -> Update | None:
    """Return the update for one agentknit event; most have no ACP counterpart."""
    if event == "content_delta" and data["text"]:
        return _chunk("agent_message_chunk", data["text"])
    if event == "reasoning_delta" and data["text"]:
        return _chunk("agent_thought_chunk", data["text"])
    if event == "tool_call":
        args = data.get("args")
        return _tool_call(
            str(data["call_id"]), str(data["name"]), args if isinstance(args, dict) else {}
        )
    if event == "tool_result":
        return _tool_result(str(data["call_id"]), str(data.get("result") or ""))
    if event == "rate_limit_wait":
        return {
            "sessionUpdate": "notice",
            "severity": "warning",
            "title": f"Rate limited by the provider: waiting {round(data['delay'])} s",
        }
    return None
