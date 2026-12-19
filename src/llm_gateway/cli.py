"""Command line: start the gateway, or create a key without starting it."""

from __future__ import annotations

import argparse
import logging
import os
from decimal import Decimal
from pathlib import Path

import uvicorn
from dotenv import load_dotenv
from pydantic import ValidationError

from .app import MIN_ADMIN_KEY_LENGTH, NewKey, add_key, create_app, describe
from .config import load_config
from .errors import GatewayError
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
        store = Store(config.database)
        try:
            new = NewKey(
                name=args.name,
                routes=args.route,
                requests_per_minute=args.rpm,
                tokens_per_minute=args.tpm,
                monthly_budget_usd=args.budget,
            )
            print(add_key(config, store, new)[1])
        except ValidationError as error:
            parser.error(describe(error))
        except GatewayError as error:
            parser.error(error.message)
        finally:
            store.close()
        return

    admin_key = os.environ.get("GATEWAY_ADMIN_KEY", "")
    if len(admin_key) < MIN_ADMIN_KEY_LENGTH:
        parser.error(f"set GATEWAY_ADMIN_KEY to at least {MIN_ADMIN_KEY_LENGTH} characters")
    logging.basicConfig(format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    # One worker on purpose: rate limits and circuit breakers live in this process's memory.
    uvicorn.run(create_app(config, admin_key), host=args.host, port=args.port, workers=1)
