"""Command line: start the gateway, or create a key without starting it."""

from __future__ import annotations

import argparse
import os
from decimal import Decimal
from pathlib import Path

import uvicorn
from dotenv import load_dotenv

from .app import MIN_ADMIN_KEY_LENGTH, NANO, create_app
from .config import load_config
from .store import Store


def main() -> None:
    parser = argparse.ArgumentParser(prog="llm-gateway", description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(os.environ.get("GATEWAY_CONFIG", "gateway.yaml")))
    commands = parser.add_subparsers(dest="command", required=True)

    serve = commands.add_parser("serve", help="start the gateway")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)

    create = commands.add_parser("create-key", help="create a client key and print it once")
    create.add_argument("name")
    create.add_argument("--route", action="append", help="allow only this route (repeatable)")
    create.add_argument("--rpm", type=int, help="requests per minute")
    create.add_argument("--tpm", type=int, help="tokens per minute")
    create.add_argument("--budget", type=Decimal, help="dollars per calendar month (UTC)")

    args = parser.parse_args()
    if not args.config.exists():
        parser.error(f"{args.config} not found. Copy gateway.example.yaml to gateway.yaml to start.")
    # .env and the database live next to the config file, wherever the command is run from.
    folder = args.config.resolve().parent
    load_dotenv(folder / ".env")
    config = load_config(args.config)
    config = config.model_copy(update={"database": str(folder / config.database)})

    if args.command == "create-key":
        unknown = set(args.route or []) - set(config.routes)
        if unknown:
            parser.error(f"unknown routes: {', '.join(sorted(unknown))}")
        store = Store(config.database)
        budget = None if args.budget is None else int(args.budget * NANO)
        _, secret = store.create_key(args.name, args.route, args.rpm, args.tpm, budget)
        store.close()
        print(secret)
        return

    admin_key = os.environ.get("GATEWAY_ADMIN_KEY", "")
    if len(admin_key) < MIN_ADMIN_KEY_LENGTH:
        parser.error(f"set GATEWAY_ADMIN_KEY to at least {MIN_ADMIN_KEY_LENGTH} characters")
    # One worker on purpose: rate limits and circuit breakers live in this process's memory.
    uvicorn.run(create_app(config, admin_key), host=args.host, port=args.port, workers=1)
