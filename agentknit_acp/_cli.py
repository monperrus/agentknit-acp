"""Command line: serve ACP on stdio, or set up what is around it."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

from ._harness_remote import install
from ._models import load_models, models_path
from ._server import Server
from ._stdio import Channel
from ._store import Store


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agentknit-acp",
        description="Serve agentknit coding agents over the Agent Client Protocol (stdio).",
        epilog="Without a command, speaks ACP on stdin and stdout until stdin closes.",
    )
    commands = parser.add_subparsers(dest="command", metavar="COMMAND")
    models = commands.add_parser("models", help="list the models a client can choose from")
    models.add_argument("--json", action="store_true", help="print JSON")
    remote = commands.add_parser(
        "install-harness-remote",
        help="register agentknit in Harness Remote (silent when nothing changes)",
    )
    remote.add_argument(
        "--state-dir",
        type=Path,
        default=Path.home() / ".harness-remote",
        help="the daemon's state directory (default: %(default)s)",
    )
    remote.add_argument("--json", action="store_true", help="print JSON")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the command line and return its exit code."""
    args = _parser().parse_args(argv)
    try:
        if args.command == "install-harness-remote":
            return _install(args.state_dir.expanduser(), args.json)
        models = load_models()
    except (OSError, ValueError) as exc:
        print(f"agentknit-acp: {exc}", file=sys.stderr)
        return 1
    if args.command == "models":
        if args.json:
            print(json.dumps({"path": str(models_path()), "models": models}))
        else:
            for model in models:
                print(f"{model['id']}\t{model['inference_db'] or model['endpoint']}")
        return 0
    Server(Channel(), Store(), models).serve()
    return 0


def _install(state_directory: Path, as_json: bool) -> int:
    # An absolute path: a daemon started by a service manager has another PATH.
    command = shutil.which(sys.argv[0]) or shutil.which("agentknit-acp")
    if command is None:
        raise ValueError("cannot find the agentknit-acp command")
    path, changed = install(str(Path(command).absolute()), state_directory)
    if as_json:
        print(json.dumps({"path": str(path), "changed": changed}))
    elif changed:
        print(f"{path}: written; restart the Harness Remote daemon to load it")
    return 0
