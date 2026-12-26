"""Read the tables of a crawl, from SQLite or Parquet."""

import sqlite3
from collections.abc import Callable, Iterator
from contextlib import closing
from pathlib import Path

import pandas as pd
import pyarrow.dataset as ds

CHUNK_ROWS = 500_000


def find_parts(path: Path) -> list[Path]:
    """The SQLite files and Parquet directories that make up the crawl at ``path``."""
    if path.is_file():
        return [path]
    parquet = [p.parent for p in path.rglob("site_visits") if p.is_dir()]
    parts = sorted([*path.rglob("*.sqlite"), *parquet])
    if not parts:
        raise FileNotFoundError(f"no *.sqlite file or site_visits directory in {path}")
    return parts


def _chunks(part: Path, table: str, columns: list[str]) -> Iterator[pd.DataFrame]:
    if part.is_dir():
        if (part / table).is_dir():
            dataset = ds.dataset(part / table, format="parquet")
            present = [c for c in columns if c in dataset.schema.names]
            for batch in dataset.to_batches(columns=present, batch_size=CHUNK_ROWS):
                yield batch.to_pandas()
        return
    uri = f"{part.resolve().as_uri()}?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        existing = {row[1] for row in db.execute(f"PRAGMA table_info({table})")}
        if present := [c for c in columns if c in existing]:
            query = f"SELECT {', '.join(present)} FROM {table}"
            yield from pd.read_sql_query(query, db, chunksize=CHUNK_ROWS)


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


def has_table(part: Path, table: str) -> bool:
    return next(_chunks(part, table, ["visit_id"]), None) is not None


def count_rows(part: Path, table: str) -> pd.Series:
    """Rows per visit_id."""
    counts = read(part, table, ["visit_id"], lambda c: c.value_counts().reset_index())
    return counts.groupby("visit_id")["count"].sum()
