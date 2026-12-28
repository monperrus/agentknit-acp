# agentknit-acp

An [Agent Client Protocol](https://agentclientprotocol.com) (ACP) server for
[agentknit](https://github.com/monperrus/agentknit) coding agents. It lets an ACP client, such as
[Harness Remote](https://github.com/giuliastro/harness-remote), create agentknit sessions, stream
their turns, stop them and resume them.

## Install

```bash
uv tool install git+https://github.com/monperrus/agentknit-acp   # Python 3.13 or later
```

## Use with Harness Remote

agentknit is registered as a harness installed outside Harness Remote's own repository. This needs
Harness Remote with [#742](https://github.com/giuliastro/harness-remote/pull/742), merged after
3.12.0.

```bash
agentknit-acp install-harness-remote     # writes ~/.harness-remote/acp-providers/agentknit.json
harness-remote                           # agentknit is hosted next to the other harnesses
harness-remote --backend agentknit       # or make it the primary one
```

Pass `--state-dir DIR` to both commands if the daemon does not use `~/.harness-remote`.

**agentknit asks for no permission.** A tool call, shell commands included, runs as soon as the
model asks for it, with the rights of the user who runs the daemon.

## Models

`agentknit-acp models` lists the models a client can choose from. The first one is the default. The
built-in list is replaced by `~/.config/agentknit-acp/models.json` (or `$AGENTKNIT_ACP_MODELS`):

```json
[
  {"id": "kimi-k3", "name": "Kimi K3", "model": "k3", "inference_db": "kimi-coding"},
  {
    "id": "local-qwen",
    "model": "qwen3:8b",
    "endpoint": "http://127.0.0.1:11434/v1",
    "schema": {"key_env": "LOCAL_KEY", "context_window": 32768}
  }
]
```

- Give either `inference_db`, an entry of [inference-db](https://github.com/monperrus/inference-db)
  that holds the endpoint and says where its key is, or `endpoint`.
- `schema` overrides fields of the agentknit specification. For an `endpoint`, name the key's source
  there: `key_env`, or `keyring_service` and `keyring_username`. Never put a key in this file. If the
  provider reports no cache accounting, set `"strict_cache_proof": false`, or turns fail.

The model of a session can be changed between two turns; the conversation continues.

## How it works

- Each session runs in a process of its own, started by its first prompt, in the session's directory.
  agentknit's working directory and cancellation are global to a process.
- Sessions are stored in `~/.local/share/agentknit-acp/sessions/<id>/` (`$AGENTKNIT_ACP_STATE`
  replaces `~/.local/share/agentknit-acp`). Sessions started with the agentknit command line are not
  listed.
- A turn that fails (missing key, provider error, dead process) ends with a JSON-RPC error, and the
  next prompt continues from the last durable step.
- What the client was shown is kept in the session's `transcript.jsonl` and shown again by
  `session/load`. agentknit's own files hold what the model must see, which differs.
- Implemented: `initialize`, `authenticate`, `session/new`, `session/list`, `session/load`,
  `session/resume`, `session/close`, `session/prompt`, `session/cancel` and
  `session/set_config_option` (`model`). Not implemented: images, permission requests, the client's
  file system and terminals, and the `mcpServers` of a session, which are ignored.

## Develop

```bash
uv venv && uv pip install -e '.[dev]'
.venv/bin/ruff check . && .venv/bin/mypy && .venv/bin/pytest
```

The tests run the real command against a fake model on localhost; they need no key.
`e2e/harness-remote.mjs` checks the integration with a Harness Remote checkout and a real model.
