"""Keys, budgets and the usage ledger, in SQLite.

Budgets use reserve-then-settle. Before a request is sent, its worst-case cost is reserved with one
conditional UPDATE, so parallel requests cannot each see the same remaining budget and overspend it
together. When the real usage is known, the reservation is swapped for the actual cost.

Calls are synchronous. Each is one short transaction on a local file, which costs less than handing
it to a thread pool would.
"""

from __future__ import annotations

import hashlib
import json
import secrets
import sqlite3
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

from .errors import GatewayError

_SCHEMA = """
CREATE TABLE IF NOT EXISTS keys (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    hash TEXT NOT NULL UNIQUE,
    routes TEXT,
    rpm INTEGER,
    tpm INTEGER,
    budget_nano INTEGER,
    created_at TEXT NOT NULL,
    revoked_at TEXT
);
CREATE TABLE IF NOT EXISTS spend (
    key_id TEXT NOT NULL REFERENCES keys(id),
    month TEXT NOT NULL,
    spent_nano INTEGER NOT NULL DEFAULT 0,
    reserved_nano INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (key_id, month)
);
CREATE TABLE IF NOT EXISTS savings (
    key_id TEXT NOT NULL REFERENCES keys(id),
    month TEXT NOT NULL,
    saved_nano INTEGER NOT NULL,
    PRIMARY KEY (key_id, month)
);
CREATE TABLE IF NOT EXISTS requests (
    id TEXT PRIMARY KEY,
    key_id TEXT NOT NULL REFERENCES keys(id),
    created_at TEXT NOT NULL,
    route TEXT NOT NULL,
    deployment TEXT,
    status INTEGER NOT NULL,
    outcome TEXT NOT NULL,
    attempts TEXT NOT NULL,
    input_tokens INTEGER NOT NULL,
    output_tokens INTEGER NOT NULL,
    usage_estimated INTEGER NOT NULL,
    cost_nano INTEGER NOT NULL,
    latency_ms INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS requests_by_time ON requests (created_at);
"""


@dataclass(frozen=True)
class ApiKey:
    id: str
    name: str
    routes: frozenset[str] | None
    rpm: int | None
    tpm: int | None
    budget_nano: int | None


@dataclass(frozen=True)
class Reservation:
    key_id: str
    month: str
    nano: int


@dataclass(frozen=True)
class RequestRecord:
    id: str
    key_id: str
    route: str
    deployment: str | None
    status: int
    outcome: str
    attempts: list[dict[str, Any]]
    input_tokens: int
    output_tokens: int
    usage_estimated: bool
    cost_nano: int
    latency_ms: int
    saved_nano: int = 0  # what a reused answer would have cost


def _hash(secret: str) -> str:
    # The secret is 256 random bits, so a fast hash is enough: there is nothing to guess.
    return hashlib.sha256(secret.encode()).hexdigest()


def _utc_now() -> datetime:
    return datetime.now(UTC)


class Store:
    def __init__(self, path: str, now: Callable[[], datetime] = _utc_now) -> None:
        self._now = now
        self._lock = threading.Lock()
        self._db = sqlite3.connect(path, isolation_level=None, check_same_thread=False, timeout=5)
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA journal_mode = WAL")
        self._db.execute("PRAGMA synchronous = NORMAL")
        self._db.execute("PRAGMA foreign_keys = ON")
        self._db.executescript(_SCHEMA)
        self._path = path
        self._owner: sqlite3.Connection | None = None

    def close(self) -> None:
        self._db.close()
        if self._owner:
            self._owner.close()

    def check(self) -> None:
        self._read("SELECT 1 FROM keys LIMIT 1")

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            self._db.execute("BEGIN IMMEDIATE")
            try:
                yield self._db
            except BaseException:
                self._db.execute("ROLLBACK")
                raise
            self._db.execute("COMMIT")

    def _read(self, sql: str, *args: object, **named: object) -> list[sqlite3.Row]:
        with self._lock:
            return self._db.execute(sql, named or args).fetchall()

    def _month(self) -> str:
        return self._now().strftime("%Y-%m")

    def create_key(
        self,
        name: str,
        routes: list[str] | None = None,
        rpm: int | None = None,
        tpm: int | None = None,
        budget_nano: int | None = None,
    ) -> tuple[str, str]:
        """Return the new key's id and its secret. The secret is not stored and cannot be shown again."""
        key_id = "key_" + secrets.token_hex(6)
        secret = "gw-" + secrets.token_urlsafe(32)
        allowed = json.dumps(sorted(routes)) if routes is not None else None
        with self._transaction() as db:
            db.execute(
                "INSERT INTO keys (id, name, hash, routes, rpm, tpm, budget_nano, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (key_id, name, _hash(secret), allowed, rpm, tpm, budget_nano, self._now().isoformat()),
            )
        return key_id, secret

    def find_key(self, secret: str) -> ApiKey | None:
        rows = self._read("SELECT * FROM keys WHERE hash = ? AND revoked_at IS NULL", _hash(secret))
        if not rows:
            return None
        row = rows[0]
        routes = frozenset(json.loads(row["routes"])) if row["routes"] is not None else None
        return ApiKey(row["id"], row["name"], routes, row["rpm"], row["tpm"], row["budget_nano"])

    def revoke_key(self, key_id: str) -> bool:
        with self._transaction() as db:
            cursor = db.execute(
                "UPDATE keys SET revoked_at = ? WHERE id = ? AND revoked_at IS NULL",
                (self._now().isoformat(), key_id),
            )
            return cursor.rowcount == 1

    def list_keys(self) -> list[dict[str, Any]]:
        rows = self._read(
            "SELECT k.id, k.name, k.routes, k.rpm, k.tpm, k.budget_nano, k.created_at, k.revoked_at, "
            "COALESCE(s.spent_nano, 0) AS spent_nano, COALESCE(s.reserved_nano, 0) AS reserved_nano, "
            "COALESCE(v.saved_nano, 0) AS saved_nano "
            "FROM keys k LEFT JOIN spend s ON s.key_id = k.id AND s.month = :month "
            "LEFT JOIN savings v ON v.key_id = k.id AND v.month = :month ORDER BY k.created_at",
            month=self._month(),
        )
        return [{**dict(r), "routes": json.loads(r["routes"]) if r["routes"] else None} for r in rows]

    def remaining_nano(self, key: ApiKey) -> int | None:
        """What the key can still reserve this month, or None when it has no budget."""
        if key.budget_nano is None:
            return None
        rows = self._read(
            "SELECT spent_nano + reserved_nano AS used FROM spend WHERE key_id = ? AND month = ?",
            key.id,
            self._month(),
        )
        return key.budget_nano - (rows[0]["used"] if rows else 0)

    def reserve(self, key: ApiKey, nano: int) -> Reservation:
        month = self._month()
        with self._transaction() as db:
            db.execute("INSERT OR IGNORE INTO spend (key_id, month) VALUES (?, ?)", (key.id, month))
            cursor = db.execute(
                "UPDATE spend SET reserved_nano = reserved_nano + :n WHERE key_id = :k AND month = :m "
                "AND (:n = 0 OR :b IS NULL OR spent_nano + reserved_nano + :n <= :b)",
                {"n": nano, "k": key.id, "m": month, "b": key.budget_nano},
            )
            if cursor.rowcount != 1:
                raise GatewayError(
                    402, "budget_exceeded", "This key's monthly budget cannot cover the request."
                )
        return Reservation(key.id, month, nano)

    def settle(self, reservation: Reservation | None, record: RequestRecord) -> None:
        """Replace a reservation with the actual cost and write the ledger row, in one transaction."""
        with self._transaction() as db:
            if reservation is not None:
                db.execute(
                    "UPDATE spend SET reserved_nano = reserved_nano - ?, spent_nano = spent_nano + ? "
                    "WHERE key_id = ? AND month = ?",
                    (reservation.nano, record.cost_nano, reservation.key_id, reservation.month),
                )
            if record.saved_nano:
                db.execute(
                    "INSERT INTO savings VALUES (?, ?, ?) "
                    "ON CONFLICT DO UPDATE SET saved_nano = saved_nano + excluded.saved_nano",
                    (record.key_id, self._month(), record.saved_nano),
                )
            db.execute(
                "INSERT INTO requests VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    record.id,
                    record.key_id,
                    self._now().isoformat(),
                    record.route,
                    record.deployment,
                    record.status,
                    record.outcome,
                    json.dumps(record.attempts),
                    record.input_tokens,
                    record.output_tokens,
                    int(record.usage_estimated),
                    record.cost_nano,
                    record.latency_ms,
                ),
            )

    def take_over(self) -> None:
        """Become the only gateway on this database, then drop reservations left by a crash.

        Dropping a running gateway's reservations would let its keys overspend. The lock is held on a file
        of its own until this process ends, however it ends.
        """
        self._owner = sqlite3.connect(f"{self._path}.lock", timeout=0, check_same_thread=False)
        try:
            self._owner.execute("BEGIN EXCLUSIVE")
        except sqlite3.OperationalError as error:
            raise RuntimeError(f"another gateway is already using {self._path}") from error
        with self._transaction() as db:
            db.execute("UPDATE spend SET reserved_nano = 0")

    def forget_requests(self, older_than_days: int) -> int:
        """Delete old ledger rows. Budgets don't change: monthly spend is kept in a table of its own."""
        cutoff = (self._now() - timedelta(days=older_than_days)).isoformat()
        with self._transaction() as db:
            return db.execute("DELETE FROM requests WHERE created_at < ?", (cutoff,)).rowcount

    def recent_requests(self, limit: int) -> list[dict[str, Any]]:
        rows = self._read(
            "SELECT r.*, k.name AS key_name FROM requests r JOIN keys k ON k.id = r.key_id "
            "ORDER BY r.created_at DESC LIMIT ?",
            limit,
        )
        return [
            {**dict(r), "attempts": json.loads(r["attempts"]), "usage_estimated": bool(r["usage_estimated"])}
            for r in rows
        ]

    def usage_by_day(self, days: int) -> list[dict[str, Any]]:
        rows = self._read(
            "SELECT substr(created_at, 1, 10) AS day, COALESCE(deployment, 'none') AS deployment, "
            "COUNT(*) AS requests, SUM(status >= 400) AS errors, SUM(input_tokens) AS input_tokens, "
            "SUM(output_tokens) AS output_tokens, SUM(cost_nano) AS cost_nano "
            "FROM requests WHERE substr(created_at, 1, 10) > date(?, ?) GROUP BY 1, 2 ORDER BY 1, 2",
            self._now().date().isoformat(),
            f"-{days} days",
        )
        return [dict(r) for r in rows]
