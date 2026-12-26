import os
import shutil
import sqlite3
import subprocess
import sys
from collections.abc import Callable
from contextlib import closing
from pathlib import Path

import pytest
from crawls import FINALIZE, GET, OK, TIMEOUT, visit, write_parquet, write_sqlite

from openwpm_utils import final_visits, load, quality, read_table, tables

Write = Callable[..., Path]


@pytest.fixture(params=[(write_sqlite, 1), (write_sqlite, 100), (write_parquet, 1)])
def write(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> Write:
    write: Write = request.param[0]
    monkeypatch.setattr(tables, "CHUNK_ROWS", request.param[1])
    return write


def test_outcomes(tmp_path: Path, write: Write) -> None:
    neterror, custom = (GET, "neterror"), "CustomCommand"
    path = write(
        tmp_path / "crawl.sqlite",
        visit(1, "ok", *OK),
        visit(2, "first failure counts", neterror, (custom, "timeout")),
        visit(3, "blocked", (GET, "error"), error="InstrumentBlockedError: ..."),
        visit(4, "blocked", (GET, "error"), error="blocked by CSP", retry=1),
        visit(5, "unknown status", *OK, (custom, None)),
        visit(6, "finalize failed", (GET, "ok"), (FINALIZE, "timeout")),
        visit(7, "never finalized", (GET, "ok")),
        visit(8, "listed", *OK),
        visit(9, "no command"),
        {"incomplete_visits": [{"visit_id": 6}, {"visit_id": 8}]},
    )
    visits = load(path).visits.sort_index()
    assert " ".join(visits.outcome) == (
        "ok neterror blocked blocked error timeout incomplete incomplete incomplete"
    )
    assert visits.index[visits.only_listed].to_list() == [8]


def test_final_visit_by_date(tmp_path: Path) -> None:
    path = write_sqlite(
        tmp_path / "crawl.sqlite",
        visit(9, "a.com", *TIMEOUT, dtg="1"),
        visit(8, "a.com", *OK, retry=1, dtg="2"),
        visit(7, "a.com", *OK, dtg="3"),  # the next round
        visit(6, "b.com", *TIMEOUT, dtg="1"),
        visit(5, "b.com", *TIMEOUT, dtg="2"),
        # Two browsers at once: the second to start was the first to finish.
        visit(4, "c.com", (GET, "ok"), dtg="1"),
        visit(3, "c.com", *OK, dtg="2"),
        visit(2, "d.com"),  # killed during its first command
        visit(1, "d.com", *TIMEOUT, retry=1, dtg="1"),
        {
            "crawl_history": visit(4, "c.com", (FINALIZE, "ok"), dtg="3")[
                "crawl_history"
            ]
        },
    )
    chosen = final_visits(load(path)).visit_id.to_dict()
    assert chosen == {"a.com": 8, "b.com": 5, "c.com": 3, "d.com": 1}


def test_final_visit_without_dates(tmp_path: Path) -> None:
    retried = visit(9, "a.com", *TIMEOUT), visit(8, "a.com", *TIMEOUT, retry=1)
    path = write_parquet(tmp_path, *retried)
    assert final_visits(load(path)).visit_id.to_dict() == {"a.com": 8}

    for retry in (0, None):  # None: the crawl script did not set it
        path = tmp_path / f"rounds-{retry}"
        for visit_id in (7, 3, 5):
            write_parquet(path, visit(visit_id, "b.com", *OK, retry=retry))
        with pytest.warns(UserWarning, match="cannot tell which visit was the first"):
            assert final_visits(load(path)).visit_id["b.com"] == 3

    dated = visit(1, "a.com", *TIMEOUT, dtg="1")
    write_sqlite(tmp_path / "mixed" / "1.sqlite", dated)
    write_parquet(tmp_path / "mixed" / "2", retried[0])
    with pytest.warns(UserWarning, match="cannot tell which visit was the first"):
        load(tmp_path / "mixed")

    write_sqlite(tmp_path / "retried" / "1.sqlite", dated)
    write_parquet(tmp_path / "retried" / "2", retried[1])
    assert final_visits(load(tmp_path / "retried")).visit_id["a.com"] == 8


def _receiver_name(symbol: str, receiver: str | None) -> str:
    return (receiver or "?") + "." + symbol


def test_what_a_visit_recorded(tmp_path: Path, write: Write) -> None:
    cookie = {
        "visit_id": 1,
        "storage_type": "cookie",
        "host": "a.com",
        "key": "id",
        "path": "/",
    }
    response = {"visit_id": 1, "request_id": 0}
    path = write(
        tmp_path / "crawl.sqlite",
        visit(1, "a.com", *OK, requests=3, symbols="xxyxz", status=403),
        visit(2, "b.com", *OK, requests=1),
        {
            "http_responses": [
                {**response, "response_status": 301, "event_ordinal": -1},
                {**response, "request_id": 1, "response_status": 200},
            ],
            "javascript": [
                {"visit_id": 1, "symbol": "x", "operation": "get", "receiver": "Node"},
                {"visit_id": 1, "symbol": None, "operation": "get"},
                {"visit_id": -1, "symbol": "w", "operation": "get"},
            ],
            "storage_changes": [
                cookie,
                cookie,
                {**cookie, "key": "lang"},
                {**cookie, "host": "b.com"},
                {**cookie, "path": "/x"},
                {**cookie, "key": "k", "storage_type": "local"},
            ],
            "dns_responses": [{"visit_id": i} for i in (-1, 1, 77)],
        },
    )
    crawl = load(path)
    row = crawl.visits.loc[1]
    assert row.drop(["retry_number", "dtg", "only_listed"]).to_dict() == {
        "site_url": "a.com",
        "outcome": "ok",
        "http_status": 403,  # neither the redirect before it nor the image after it
        "http_requests": 3,
        "http_responses": 3,
        "http_redirects": 0,
        "dns_responses": 1,
        "navigations": 0,
        "javascript": 7,
        "storage_changes": 6,
        "third-party requests": 2,
        "third-party domains": 1,  # two hosts of tracker.co.uk
        "cookies": 4,
        "JS symbols": 4,
    }
    assert crawl.outside_visits[lambda n: n > 0].to_dict() == {
        "dns_responses": 2,
        "javascript": 1,
    }
    calls = crawl.symbols.fillna("NULL").set_index("symbol").calls
    assert calls.to_dict() == {"x": 4, "y": 1, "z": 1, "NULL": 1}


def test_rename_symbol(tmp_path: Path, write: Write) -> None:
    records = visit(1, "a.com", *OK, symbols="xxy")
    records["javascript"][0]["receiver"] = "Node"
    records["javascript"][2]["symbol"] = None
    symbols = load(write(tmp_path / "1.sqlite", records), _receiver_name).symbols
    calls = symbols.fillna("NULL").set_index("symbol").calls
    assert calls.to_dict() == {"Node.x": 1, "?.x": 1, "NULL": 1}

    silent = write(tmp_path / "2.sqlite", visit(2, "b.com", *OK))
    renamed = load(silent, _receiver_name).symbols
    assert renamed.dtypes.equals(load(silent).symbols.dtypes)


def test_quality(tmp_path: Path) -> None:
    silent = visit(3, "silent.com", *OK, requests=1, symbols="x")
    silent["http_responses"] = []
    path = write_sqlite(
        tmp_path / "crawl.sqlite",
        visit(1, "error400.com", *OK, requests=3, symbols="x", status=400),
        visit(2, "empty.com", *OK),
        silent,
        visit(4, "retried.com", *TIMEOUT, requests=5, dtg="1"),
        visit(5, "retried.com", *OK, requests=1, retry=1, dtg="2"),
        visit(6, "twice.com", *OK, requests=7, symbols="x", dtg="1"),
        visit(7, "twice.com", *OK, requests=2, dtg="2"),
        visit(8, "listed.com", *OK, requests=2),
        visit(9, "dead.com", (GET, "neterror"), dtg="1"),
        visit(10, "dead.com", (GET, "neterror"), retry=1, dtg="2"),
        {
            "incomplete_visits": [{"visit_id": 8}],
            "http_requests": [{"visit_id": -1}, {"visit_id": 77}],
        },
    )
    crawl = load(path)

    table = quality.outcome_table(crawl)
    assert table.visits.to_list() == [6, 0, 1, 2, 0, 1]
    assert table.sites.to_list() == [5, 0, 0, 1, 0, 1]
    assert table["share of sites"]["ok"] == 5 / 7
    assert quality.checks(crawl).to_dict() == {
        "sites visited more than once": 3,
        "sites ok more than once": 1,
        "sites ok, but not at every attempt": 1,
        "sites ok without HTTP requests": 1,
        "sites ok with requests but no responses": 1,
        "sites ok without JavaScript rows": 2,
        "sites ok with HTTP status >= 400": 1,
        "visits incomplete only by incomplete_visits": 1,
    }
    assert dict(quality.coverage(crawl).loc["http_requests"]) == {
        "rows": 3 + 0 + 1 + 1 + 7,
        "sites with rows": 4,
        "share of ok sites": 4 / 5,
        "median rows per site": 1,
        "rows of no visit": 2,
    }


def test_read_table(tmp_path: Path, write: Write) -> None:
    path = write(
        tmp_path / "crawl.sqlite",
        visit(1, "a.com", *TIMEOUT, requests=5),
        visit(2, "a.com", *OK, requests=3, retry=1),
        visit(3, "b.com", *TIMEOUT, requests=2),
    )
    crawl = load(path)
    requests = read_table(crawl, "http_requests", ["request_id"])
    assert requests.to_dict("list") == {
        "visit_id": [2, 2, 2],
        "request_id": [0, 1, 2],
        "site_url": ["a.com"] * 3,
    }
    assert read_table(crawl, "http_requests", ["visit_id", "request_id"]).equals(
        requests
    )
    for table, column in [("http_request", "url"), ("http_requests", "urll")]:
        with pytest.raises(ValueError, match=rf"{table} .*'{column}'"):
            read_table(crawl, table, [column])


def test_older_crawls(tmp_path: Path) -> None:
    path = write_sqlite(tmp_path / "old.sqlite", visit(1, "a.com", *OK))
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("DROP TABLE storage_changes")
        db.execute("CREATE TABLE javascript_cookies (visit_id, host, name, path)")
        db.executemany(
            "INSERT INTO javascript_cookies VALUES (1, 'a.com', ?, '/')",
            [("id",), ("id",), ("lang",)],
        )
    visits = load(path).visits
    assert [*visits.loc[1, ["javascript_cookies", "cookies"]]] == [3, 2]
    assert "storage_changes" not in visits

    write_sqlite(tmp_path / "new.sqlite", visit(2, "b.com", *OK))
    mixed = load(tmp_path).visits
    assert mixed.javascript_cookies.to_dict() == {1: 3, 2: 0}


def test_crawls_before_v0_14(tmp_path: Path) -> None:
    def write(version: str | bytes, *commands: tuple[str, str]) -> Path:
        path = tmp_path / f"{len(list(tmp_path.iterdir()))}.sqlite"
        task = [{"openwpm_version": version}]
        return write_sqlite(path, visit(1, "a.com", *commands), {"task": task})

    # The recorded version can be that of another repository, or only a commit.
    for version in ("v0.3.0", "0123456"):
        assert load(write(version, *OK)).visits.outcome.to_list() == ["ok"]

    old = [(f"<class 'openwpm.Commands.Types.{name}'>", "ok") for name, _ in OK]
    for recorded in (b"0123456", "v2.0"):
        name = recorded.decode() if isinstance(recorded, bytes) else recorded
        with pytest.raises(ValueError, match=rf"before v0\.14, .* version: {name}$"):
            load(write(recorded, *old))
    with pytest.raises(ValueError, match=r"before v0\.14, which is not supported$"):
        load(write_parquet(tmp_path / "parquet", visit(1, "a.com", *old)))

    path = write("v0.11.0")
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("ALTER TABLE site_visits ADD crawl_id")
    with pytest.raises(ValueError, match=r"before v0\.14"):
        load(path)


def test_several_files(tmp_path: Path) -> None:
    first = write_sqlite(tmp_path / "1.sqlite", visit(1, "a.com", *TIMEOUT, dtg="1"))
    write_sqlite(
        tmp_path / "2" / "crawl.sqlite", visit(2, "a.com", *OK, requests=2, dtg="2")
    )
    (tmp_path / "killed-at-start.sqlite").touch()
    with pytest.warns(UserWarning, match="has no site_visits table"):
        crawl = load(tmp_path, jobs=2)
    assert final_visits(crawl).visit_id.to_dict() == {"a.com": 2}
    # The first file has no responses.
    responses = read_table(crawl, "http_responses", ["response_status"])
    assert responses.response_status.dtype == "int64"
    assert crawl.visits.http_status.dtype == "float64"

    shutil.copy(first, tmp_path / "merged.sqlite")
    with pytest.warns(UserWarning), pytest.raises(ValueError, match="merged copy"):
        load(tmp_path)


def test_file_without_visits(tmp_path: Path) -> None:
    no_visit = {"visit_id": -1}
    lost = {"http_requests": [no_visit] * 3, "storage_changes": [no_visit]}
    write_sqlite(tmp_path / "1.sqlite", lost)
    with pytest.raises(ValueError, match="no visits"):
        load(tmp_path)

    write_parquet(tmp_path / "2", visit(1, "a.com", *OK, requests=2))
    table = quality.coverage(load(tmp_path))[["rows", "rows of no visit"]]
    assert [*table.loc["http_requests"]] == [2, 3]
    assert [*table.loc["storage_changes"]] == [0, 1]


def test_no_crawl(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load(tmp_path)
    text = tmp_path / "notes.txt"
    text.write_text("not a database " * 100)
    with pytest.raises(ValueError, match=r"notes\.txt: .*not a database$"):
        load(text)


def test_killed_while_writing(tmp_path: Path) -> None:
    path = write_sqlite(tmp_path / "crawl.sqlite", visit(1, "a.com", *OK, requests=900))
    killed = """if True:
        import os, sqlite3, sys
        db = sqlite3.connect(sys.argv[1])
        db.execute("PRAGMA cache_size = 1")
        db.execute("UPDATE http_requests SET url = 'lost'")
        os._exit(0)
    """
    subprocess.run([sys.executable, "-c", killed, path], check=True)
    with pytest.raises(ValueError, match=r"crawl\.sqlite.*open the file once"):
        load(path)

    # The remedy that the message names.
    with closing(sqlite3.connect(path)) as db:
        db.execute("SELECT * FROM site_visits").fetchall()
    assert not os.path.exists(f"{path}-journal")
    assert load(path).visits.loc[1, "third-party requests"] == 899
