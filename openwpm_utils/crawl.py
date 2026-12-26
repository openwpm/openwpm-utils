"""Load a whole crawl: what became of each visit and what it recorded."""

import warnings
from collections.abc import Collection
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import partial
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

from openwpm_utils.records import (
    RenameSymbol,
    cookies,
    http_status,
    symbol_calls,
    third_parties,
)
from openwpm_utils.tables import count_rows, find_parts, has_table, read

OUTCOMES = ["ok", "blocked", "timeout", "neterror", "error", "incomplete"]
TABLES = [
    "http_requests",
    "http_responses",
    "http_redirects",
    "dns_responses",
    "navigations",
    "javascript",
]
# Crawls have the first; those made before it existed have the second.
COOKIE_TABLES = ["storage_changes", "javascript_cookies"]
RECORDED = [
    *TABLES,
    *COOKIE_TABLES,
    "third-party requests",
    "third-party domains",
    "cookies",
    "JS symbols",
]
OUTSIDE_VISITS = -1  # visit_id of records that arrived between two visits


@dataclass(frozen=True)
class Crawl:
    parts: list[Path]
    """The SQLite files and Parquet directories it consists of."""
    visits: pd.DataFrame
    """One row per visit_id: site_url, outcome, http_status and what was recorded."""
    symbols: pd.DataFrame
    """Calls per visit_id, symbol and operation."""
    outside_visits: pd.Series
    """Rows per table with visit_id -1. They belong to no site."""


def outcomes(history: pd.DataFrame, incomplete: pd.Series) -> pd.Series:
    """What became of each visit_id, from crawl_history and incomplete_visits.

    ok          every command succeeded and the visit was finalized
    blocked     the page's Content Security Policy stopped js_instrument
    timeout, neterror, error
                status of the first command that failed; error if it is unknown
    incomplete  no command failed, but the visit was not finalized or is listed in
                incomplete_visits: records may be missing
    """
    finalize = history.command == "FinalizeCommand"
    succeeded = history.command_status == "ok"
    failed = history[~succeeded].drop_duplicates("visit_id")
    blocked = failed.error.astype("str").str.contains(
        "InstrumentBlockedError|blocked by CSP"
    )
    status = (
        failed.command_status.where(failed.command_status.isin(OUTCOMES), "error")
        .mask(blocked, "blocked")
        .set_axis(failed.visit_id)
    )
    visit_ids = pd.Index(history.visit_id.unique(), name="visit_id")
    complete = visit_ids.isin(history.visit_id[finalize & succeeded])
    complete &= ~visit_ids.isin(incomplete)
    default = pd.Series(np.where(complete, "ok", "incomplete"), index=visit_ids)
    return status.reindex(visit_ids).fillna(default)


def _load_part(part: Path, rename_symbol: RenameSymbol | None) -> Crawl | None:
    if not has_table(part, "site_visits"):
        return None
    visits = read(part, "site_visits", ["visit_id", "site_url"]).set_index("visit_id")
    history = read(
        part,
        "crawl_history",
        ["visit_id", "command", "command_status", "error", "retry_number", "dtg"],
    )
    listed = read(part, "incomplete_visits", ["visit_id"]).visit_id
    last_command = history.drop_duplicates("visit_id", keep="last")
    visits = visits.join(last_command.set_index("visit_id")[["retry_number", "dtg"]])
    visits["outcome"] = outcomes(history, listed)
    visits["outcome"] = visits.outcome.fillna("incomplete")  # no command at all
    visits["only_listed"] = (visits.outcome == "incomplete") & visits.index.isin(
        history.visit_id[
            (history.command == "FinalizeCommand") & (history.command_status == "ok")
        ]
    )
    visits["http_status"] = http_status(part)

    third = read(
        part, "http_requests", ["visit_id", "url", "top_level_url"], third_parties
    ).groupby("visit_id")
    symbols = symbol_calls(part, rename_symbol)
    # A Parquet crawl has no directory for a table without records.
    tables = TABLES + [t for t in COOKIE_TABLES if has_table(part, t)]
    rows = {table: count_rows(part, table) for table in tables}
    counts = {
        **rows,
        "third-party requests": third.size(),
        "third-party domains": third.domain.nunique(),
        "cookies": cookies(part),
        "JS symbols": symbols.groupby("visit_id").size(),
    }
    visits = visits.assign(
        **{name: n.reindex(visits.index, fill_value=0) for name, n in counts.items()}
    )
    outside = {t: n[n.index == OUTSIDE_VISITS].sum() for t, n in rows.items()}
    return Crawl(
        [part],
        visits,
        symbols[symbols.visit_id != OUTSIDE_VISITS],
        pd.Series(outside).astype(int),
    )


def load(
    path: str | Path, rename_symbol: RenameSymbol | None = None, jobs: int = 1
) -> Crawl:
    """Load a SQLite file, a Parquet directory, or a directory with several of them.

    Every OpenWPM process writes its own file, and a site can be retried in another
    process than before, so nothing about a site can be decided per file. visit_id
    is a random 53-bit number and safe to use across files; row ids and task_id
    start at 1 in each SQLite file and are not.

    ``jobs`` > 1 reads that many files in parallel. A script then has to call this
    under ``if __name__ == "__main__":``, and ``rename_symbol`` has to be a named
    function of a module.
    """
    parts = find_parts(Path(path))
    load_part = partial(_load_part, rename_symbol=rename_symbol)
    if min(jobs, len(parts)) == 1:
        loaded = [load_part(part) for part in parts]
    else:
        with ProcessPoolExecutor(min(jobs, len(parts)), get_context("spawn")) as pool:
            loaded = list(pool.map(load_part, parts))
    for part, crawl in zip(parts, loaded, strict=True):
        if crawl is None:
            warnings.warn(
                f"{part} has no tables, its process never started crawling",
                stacklevel=2,
            )
    crawls = [crawl for crawl in loaded if crawl is not None and len(crawl.visits)]
    if not crawls:
        raise ValueError(f"no visits in {path}")
    visits = pd.concat([crawl.visits for crawl in crawls])
    outside = pd.concat([crawl.outside_visits for crawl in crawls], axis=1).sum(axis=1)
    if not set(COOKIE_TABLES) & set(visits):
        # Parquet without any storage record. Missing, it would not be compared.
        visits[COOKIE_TABLES[0]] = 0
        outside[COOKIE_TABLES[0]] = 0
    recorded = [name for name in RECORDED if name in visits]
    visits[recorded] = visits[recorded].fillna(0).astype(int)
    if visits.index.has_duplicates:
        raise ValueError(f"visits occur twice in {path}: is there a merged copy?")
    return Crawl(
        [part for crawl in crawls for part in crawl.parts],
        visits,
        pd.concat([crawl.symbols for crawl in crawls], ignore_index=True),
        outside.astype(int),
    )


def final_visits(crawl: Crawl) -> pd.DataFrame:
    """One visit per site_url: the first that was ok, else the last attempt.

    Counting every attempt would give the sites that fail more weight.
    """
    # Parquet has no dtg; there, retry_number decides.
    ordered = crawl.visits.reset_index().sort_values(
        ["dtg", "retry_number"], kind="stable"
    )
    ok = ordered[ordered.outcome == "ok"].drop_duplicates("site_url")
    failed = ordered[~ordered.site_url.isin(ok.site_url)]
    last = failed.drop_duplicates("site_url", keep="last")
    return pd.concat([ok, last]).set_index("site_url").sort_index()


def read_table(
    crawl: Crawl, table: str, columns: list[str], keep: Collection[str] = ("ok",)
) -> pd.DataFrame:
    """Rows of any table, with site_url, from the one visit per site to analyse.

    Failed visits are left out unless ``keep`` names other outcomes.
    """
    final = final_visits(crawl).reset_index().set_index("visit_id")
    sites = final.site_url[final.outcome.isin(keep)]

    def of_these_visits(chunk: pd.DataFrame) -> pd.DataFrame:
        site_url = chunk.visit_id.map(sites)
        return chunk.assign(site_url=site_url).dropna(subset=["site_url"])

    rows = [
        read(part, table, list(dict.fromkeys(["visit_id", *columns])), of_these_visits)
        for part in crawl.parts
    ]
    return pd.concat(rows, ignore_index=True)
