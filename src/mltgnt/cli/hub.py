"""mltgnt.cli.hub — hub serve subcommand."""

from __future__ import annotations

import argparse
from pathlib import Path

from mltgnt.exceptions import DependencyError
from mltgnt.media.hub.server import load_server_config, serve

_HUB_EXTRA_HINT = "pip install 'mltgnt[hub]'"


def register(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    hub_parser = subparsers.add_parser("hub", help="Hub relay server commands")
    hub_sub = hub_parser.add_subparsers(dest="hub_cmd", required=True)

    serve_parser = hub_sub.add_parser("serve", help="Run the hub FastAPI server from a YAML config")
    serve_parser.add_argument("config", help="Path to hub server YAML")
    serve_parser.set_defaults(handler=_serve)


def execute(args: argparse.Namespace) -> int:
    return int(args.handler(args))


def _serve(args: argparse.Namespace) -> int:
    path = Path(args.config)
    config = load_server_config(path)
    try:
        serve(config)
    except ImportError as exc:
        raise DependencyError(str(exc), hint=_HUB_EXTRA_HINT) from exc
    return 0
