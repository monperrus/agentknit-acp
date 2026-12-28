"""The models a client can choose from: a built-in catalog, or the user's own JSON file."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, TypedDict


class Model(TypedDict):
    """One selectable model; exactly one of ``inference_db`` and ``endpoint`` is non-empty."""

    id: str
    name: str
    model: str
    inference_db: str
    endpoint: str
    schema: dict[str, Any]


_STREAMING = {"streaming": {"supported": True}}

# The first model is the default of a new session.
_BUILT_IN: list[dict[str, Any]] = [
    {
        "id": "kimi-k3",
        "name": "Kimi K3",
        "model": "k3",
        "inference_db": "kimi-coding",
        "schema": {
            "provider_api_support": _STREAMING,
            "reports_cache_on_hit_only": True,
            "context_window": 1048576,
            "compaction_trigger_tokens": 786432,
        },
    },
    {
        "id": "glm-5.3",
        "name": "GLM 5.3",
        "model": "glm-5.3",
        "inference_db": "zai-coding",
        "schema": {"provider_api_support": _STREAMING, "context_window": 1048576},
    },
    {
        "id": "deepseek-v4-flash",
        "name": "DeepSeek V4 Flash",
        "model": "deepseek-v4-flash",
        "inference_db": "deepseek",
        "schema": {
            "provider_api_support": _STREAMING,
            "context_window": 1048576,
            "cache_ttl_seconds": 21600,
        },
    },
]


def models_path() -> Path:
    """Where the user's catalog is read from."""
    override = os.environ.get("AGENTKNIT_ACP_MODELS")
    if override:
        return Path(override).expanduser()
    return Path.home() / ".config" / "agentknit-acp" / "models.json"


def _parse(raw: Any, where: str) -> Model:
    if not isinstance(raw, dict):
        raise ValueError(f"{where}: must be an object")
    known = {"id", "name", "model", "inference_db", "endpoint", "schema"}
    unknown = sorted(set(raw) - known)
    if unknown:
        raise ValueError(f"{where}: unknown field {unknown[0]!r}")
    for field in ("id", "name", "model", "inference_db", "endpoint"):
        if field in raw and not (isinstance(raw[field], str) and raw[field]):
            raise ValueError(f"{where}: {field!r} must be a non-empty string")
    if "id" not in raw:
        raise ValueError(f"{where}: 'id' is required")
    if ("inference_db" in raw) == ("endpoint" in raw):
        raise ValueError(f"{where}: give exactly one of 'inference_db' and 'endpoint'")
    schema = raw.get("schema", {})
    if not isinstance(schema, dict):
        raise ValueError(f"{where}: 'schema' must be an object")
    model_id: str = raw["id"]
    return Model(
        id=model_id,
        name=str(raw.get("name", model_id)),
        model=str(raw.get("model", model_id)),
        inference_db=raw.get("inference_db", ""),
        endpoint=raw.get("endpoint", ""),
        schema=schema,
    )


def load_models() -> list[Model]:
    """Return the catalog; a wrong user file is an error, never silently replaced."""
    path = models_path()
    try:
        raw = json.loads(path.read_text())
    except FileNotFoundError:
        raw = _BUILT_IN
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path}: invalid JSON ({exc})") from exc
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"{path}: must be a non-empty array of models")
    models = [_parse(entry, f"{path}: model {index + 1}") for index, entry in enumerate(raw)]
    ids = [model["id"] for model in models]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{path}: two models have the same 'id'")
    return models
