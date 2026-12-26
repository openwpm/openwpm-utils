"""Small crawls with known results, written the way OpenWPM stores them."""

import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

Records = dict[str, list[dict[str, Any]]]

INT, STR = pa.int64(), pa.string()
# The columns of OpenWPM's schema that the package reads.
SCHEMA = {
    "site_visits": {"visit_id": INT, "site_url": STR},
    "crawl_history": {
        "visit_id": INT,
        "command": STR,
        "command_status": STR,
        "error": STR,
        "retry_number": INT,
    },
    "incomplete_visits": {"visit_id": INT},
    "http_requests": {
        "visit_id": INT,
        "request_id": INT,
        "url": STR,
        "top_level_url": STR,
        "resource_type": STR,
    },
    "http_responses": {
        "visit_id": INT,
        "request_id": INT,
        "response_status": INT,
        "event_ordinal": INT,
    },
    "http_redirects": {"visit_id": INT},
    "dns_responses": {"visit_id": INT},
    "navigations": {"visit_id": INT},
    "javascript": {
        "visit_id": INT,
        "symbol": STR,
        "operation": STR,
        "receiver": STR,
    },
    "storage_changes": {
        "visit_id": INT,
        "storage_type": STR,
        "operation": STR,
        "host": STR,
        "key": STR,
        "path": STR,
    },
}

GET, FINALIZE = "GetCommand", "FinalizeCommand"
CSP = "InstrumentBlockedError: ('JS instrumentation failed for ...', ...)"
OK = ((GET, "ok"), (FINALIZE, "ok"))
TIMEOUT = ((GET, "timeout"),)


def visit(
    visit_id: int,
    site: str,
    *commands: tuple[str, str | None],
    requests: int = 0,
    symbols: tuple[str, ...] = (),
    status: int = 200,
    error: str | None = None,
    retry: int = 0,
) -> Records:
    """A visit whose first request is the page and whose others are third-party."""
    page = f"https://www.{site}/"
    urls = [page, *(f"https://cdn{i}.tracker.co.uk/x" for i in range(1, requests))]
    ids = {"visit_id": visit_id}
    return {
        "site_visits": [{**ids, "site_url": f"https://{site}"}],
        "crawl_history": [
            {
                **ids,
                "command": command,
                "command_status": outcome,
                "error": error,
                "retry_number": retry,
            }
            for command, outcome in commands
        ],
        "http_requests": [
            {
                **ids,
                "request_id": i,
                "url": url,
                "top_level_url": page,
                "resource_type": "image" if i else "main_frame",
            }
            for i, url in enumerate(urls[:requests])
        ],
        "http_responses": [
            {**ids, "request_id": 0, "response_status": s, "event_ordinal": i}
            for i, s in enumerate([301, status] if requests else [])
        ],
        "javascript": [{**ids, "symbol": s, "operation": "get"} for s in symbols],
    }


def merge(*parts: Records) -> Records:
    tables = {table for part in parts for table in part}
    return {t: [row for part in parts for row in part.get(t, [])] for t in tables}


def cookie(visit_id: int, name: str, operation: str = "set") -> dict[str, Any]:
    return {
        "visit_id": visit_id,
        "storage_type": "cookie",
        "operation": operation,
        "host": "a.com",
        "key": name,
        "path": "/",
    }


# The retry of b.com ran in another process than its first attempt.
CRAWL_A = [
    merge(
        visit(11, "a.com", *OK, requests=3, symbols=("x", "x", "y")),
        visit(12, "b.com", *TIMEOUT, requests=5, symbols=("x", "z")),
        visit(13, "blocked.com", (GET, "error"), requests=2, error=CSP),
        visit(14, "listed.com", *OK, requests=2),
        {
            "incomplete_visits": [{"visit_id": 12}, {"visit_id": 14}],
            "http_requests": [
                {"visit_id": -1, "request_id": 9, "url": "https://a.com"}
            ],
            "storage_changes": [
                cookie(11, "id"),
                cookie(11, "id", "remove"),
                cookie(11, "lang"),
                {**cookie(11, "key"), "storage_type": "local"},
            ],
        },
    ),
    merge(
        visit(21, "b.com", *OK, requests=1, symbols=("x",), status=403, retry=1),
        visit(22, "onlya.com", *OK, requests=7, symbols=("y",)),
        visit(23, "dead.com", (GET, "neterror"), error="dnsNotFound"),
        visit(24, "dead.com", (GET, "neterror"), error="dnsNotFound", retry=1),
    ),
]
CRAWL_B = [
    merge(
        visit(31, "a.com", *OK, requests=7, symbols=("x", "z")),
        visit(32, "b.com", *OK, requests=1, symbols=("x",)),
        visit(33, "blocked.com", (GET, "error"), requests=2, error=CSP),
        visit(34, "listed.com", (GET, "ok")),
        visit(35, "onlya.com", *TIMEOUT, requests=4, symbols=("y",)),
        visit(36, "dead.com", (GET, "neterror"), error="dnsNotFound"),
    )
]
# CRAWL_A once more: a.com made 1 request instead of 3 and did not touch y.
CRAWL_A_AGAIN = [
    merge(
        visit(41, "a.com", *OK, requests=1, symbols=("x",)),
        visit(42, "b.com", *OK, requests=1, symbols=("x",)),
        visit(43, "blocked.com", (GET, "error"), requests=2, error=CSP),
        visit(44, "listed.com", (GET, "ok")),
        visit(45, "onlya.com", *OK, requests=7, symbols=("y",)),
        visit(46, "dead.com", (GET, "neterror"), error="dnsNotFound"),
    )
]


def write_sqlite(path: Path, shards: list[Records]) -> Path:
    for i, records in enumerate(shards):
        shard = path / str(i) / "crawl-data.sqlite"
        shard.parent.mkdir(parents=True)
        with closing(sqlite3.connect(shard)) as db, db:
            for table, columns in SCHEMA.items():
                # Only SQLite has dtg.
                extra = ["dtg"] if table == "crawl_history" else []
                db.execute(f"CREATE TABLE {table} ({', '.join([*columns, *extra])})")
            for table, rows in records.items():
                for row in rows:
                    marks = ", ".join("?" * len(row))
                    db.execute(
                        f"INSERT INTO {table} ({', '.join(row)}) VALUES ({marks})",
                        list(row.values()),
                    )
    return path


def write_parquet(path: Path, shards: list[Records]) -> Path:
    for records in shards:
        for table, rows in records.items():
            if rows:  # OpenWPM writes no directory for an empty table
                schema = pa.schema(list(SCHEMA[table].items()))
                pq.write_to_dataset(
                    pa.Table.from_pylist(rows, schema=schema), path / table
                )
    return path
