"""Write small crawls the way OpenWPM stores them."""

import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

Records = dict[str, list[dict[str, Any]]]

# The columns of OpenWPM's schema that the package reads. Only SQLite has dtg.
SCHEMA = {
    "task": "openwpm_version",
    "site_visits": "visit_id site_url",
    "crawl_history": "visit_id command command_status error retry_number dtg",
    "incomplete_visits": "visit_id",
    "http_requests": "visit_id request_id url top_level_url resource_type",
    "http_responses": "visit_id request_id response_status event_ordinal",
    "http_redirects": "visit_id",
    "dns_responses": "visit_id",
    "navigations": "visit_id",
    "javascript": "visit_id symbol operation receiver",
    "storage_changes": "visit_id storage_type host key path",
}
INTEGERS = {
    "visit_id",
    "retry_number",
    "request_id",
    "response_status",
    "event_ordinal",
}

GET, FINALIZE = "GetCommand", "FinalizeCommand"
OK = ((GET, "ok"), (FINALIZE, "ok"))
TIMEOUT = ((GET, "timeout"),)


def visit(
    visit_id: int,
    site: str,
    *commands: tuple[str, str | None],
    requests: int = 0,
    symbols: str = "",
    status: int = 200,
    error: str | None = None,
    retry: int = 0,
    dtg: str | None = None,
) -> Records:
    """Its first request is the page, the others are third-party. A letter per call."""
    page = f"https://www.{site}/"
    urls = [page, *(f"https://cdn{i}.tracker.co.uk/x" for i in range(1, requests))]
    ids = {"visit_id": visit_id}
    ran = {**ids, "error": error, "retry_number": retry, "dtg": dtg}
    return {
        "site_visits": [{**ids, "site_url": site}],
        "crawl_history": [
            {**ran, "command": command, "command_status": outcome}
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
            {**ids, "request_id": 0, "response_status": status, "event_ordinal": 0}
        ][:requests],
        "javascript": [{**ids, "symbol": s, "operation": "get"} for s in symbols],
    }


def merge(*parts: Records) -> Records:
    tables = {table for part in parts for table in part}
    return {t: [row for part in parts for row in part.get(t, [])] for t in tables}


def task(version: str | bytes) -> Records:
    return {"task": [{"openwpm_version": version}]}


def write_sqlite(path: Path, *visits: Records, version: str | bytes = "0.39.0") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as db, db:
        for table, columns in SCHEMA.items():
            db.execute(f"CREATE TABLE {table} ({', '.join(columns.split())})")
        for table, rows in merge(task(version), *visits).items():
            for row in rows:
                marks = ", ".join("?" * len(row))
                insert = f"INSERT INTO {table} ({', '.join(row)}) VALUES ({marks})"
                db.execute(insert, list(row.values()))
    return path


def write_parquet(path: Path, *visits: Records) -> Path:
    for table, rows in merge(task("0.39.0"), *visits).items():
        if rows:  # OpenWPM writes no directory for an empty table
            columns = [c for c in SCHEMA[table].split() if c != "dtg"]
            schema = pa.schema(
                [(c, pa.int64() if c in INTEGERS else pa.string()) for c in columns]
            )
            pq.write_to_dataset(pa.Table.from_pylist(rows, schema=schema), path / table)
    return path
