"""Read the tables of a crawl, from SQLite or Parquet."""

import sqlite3
from collections.abc import Callable, Iterator
from contextlib import closing
from pathlib import Path

import pandas as pd
import pyarrow.dataset as ds

CHUNK_ROWS = 100_000


def find_parts(path: Path) -> list[Path]:
    """The SQLite files and Parquet directories that make up the crawl at ``path``."""
    if path.is_file():
        return [path]
    parquet = [p.parent for p in path.rglob("site_visits") if p.is_dir()]
    parts = sorted([*path.rglob("*.sqlite"), *parquet])
    if not parts:
        raise FileNotFoundError(f"no *.sqlite file or site_visits directory in {path}")
    return parts


def _query(file: Path, sql: str) -> pd.DataFrame:
    try:
        uri = f"{file.resolve().as_uri()}?mode=ro"
        with closing(sqlite3.connect(uri, uri=True)) as db:
            return pd.read_sql_query(sql, db)
    except (sqlite3.Error, pd.errors.DatabaseError) as e:
        # pandas wraps the error of sqlite3. READONLY: there is a journal to roll back.
        code = getattr(e.__cause__ or e, "sqlite_errorcode", 0) & 0xFF
        advice = ""
        if code in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_READONLY):
            advice = (
                ". If the crawl is still running, wait until it has ended. If it was "
                "killed while writing, open the file once read-write: SQLite then "
                "undoes the unfinished write"
            )
        raise ValueError(f"cannot read {file}: {e}{advice}") from e


def table_columns(part: Path, table: str) -> set[str]:
    """Empty if there is no such table."""
    if not part.is_dir():
        return set(_query(part, f"PRAGMA table_info({table})").name)
    path = part / table
    return set(ds.dataset(path).schema.names) if path.is_dir() else set()


def _chunks(part: Path, table: str, columns: list[str]) -> Iterator[pd.DataFrame]:
    existing = table_columns(part, table)
    present = [c for c in columns if c in existing]
    if not present:
        return
    if part.is_dir():
        dataset = ds.dataset(part / table)
        for batch in dataset.to_batches(columns=present, batch_size=CHUNK_ROWS):
            yield batch.to_pandas()
        return
    # Short queries: OpenWPM cannot write while one runs, and then loses records.
    select = f"SELECT rowid AS _row, {', '.join(present)} FROM {table}"
    last, size = -(2**63), CHUNK_ROWS
    while size == CHUNK_ROWS:
        chunk = _query(
            part, f"{select} WHERE rowid > {last} ORDER BY rowid LIMIT {CHUNK_ROWS}"
        )
        yield chunk.drop(columns="_row")
        last, size = chunk["_row"].max(), len(chunk)


def read(
    part: Path,
    table: str,
    columns: list[str],
    reduce: Callable[[pd.DataFrame], pd.DataFrame] = lambda chunk: chunk,
) -> pd.DataFrame:
    """The given columns of a table; those the crawl does not have are empty.

    ``reduce`` is applied to each chunk, so that a large table never has to fit
    into memory. One visit can span two chunks: aggregate the result once more.
    """
    chunks = [reduce(c.reindex(columns=columns)) for c in _chunks(part, table, columns)]
    # Concatenating empty chunks as well would change the column types.
    filled = [chunk for chunk in chunks if len(chunk)]
    if filled:
        return pd.concat(filled, ignore_index=True)
    return chunks[0] if chunks else reduce(pd.DataFrame(columns=columns))


def count_rows(part: Path, table: str) -> pd.Series:
    """Rows per visit_id."""
    counts = read(part, table, ["visit_id"], lambda c: c.value_counts().reset_index())
    return counts.groupby("visit_id")["count"].sum()
