import sqlite3
from collections.abc import Callable
from contextlib import closing
from pathlib import Path

import pandas as pd
import pytest
from crawls import (
    CRAWL_A,
    CRAWL_A_AGAIN,
    CRAWL_B,
    FINALIZE,
    GET,
    OK,
    Records,
    merge,
    visit,
    write_parquet,
    write_sqlite,
)

from openwpm_utils import compare, final_visits, load, quality, read_table

Write = Callable[[Path, list[Records]], Path]


@pytest.fixture(params=[write_sqlite, write_parquet])
def write(request: pytest.FixtureRequest) -> Write:
    chosen: Write = request.param
    return chosen


def test_outcomes_and_retries(tmp_path: Path, write: Write) -> None:
    crawl = load(write(tmp_path, CRAWL_A))

    assert crawl.visits.outcome.sort_index().to_dict() == {
        11: "ok",
        12: "timeout",
        13: "blocked",
        14: "incomplete",
        21: "ok",
        22: "ok",
        23: "neterror",
        24: "neterror",
    }
    assert final_visits(crawl).visit_id.to_dict() == {
        "https://a.com": 11,
        "https://b.com": 21,
        "https://blocked.com": 13,
        "https://dead.com": 24,
        "https://listed.com": 14,
        "https://onlya.com": 22,
    }


def test_quality(tmp_path: Path, write: Write) -> None:
    crawl = load(write(tmp_path, CRAWL_A))

    table = quality.outcome_table(crawl)
    assert table.visits.to_list() == [3, 1, 1, 2, 0, 1]
    assert table.sites.to_list() == [3, 1, 0, 1, 0, 1]
    assert quality.checks(crawl).to_list() == [2, 0, 1, 0, 0, 0, 1, 1]
    coverage = quality.coverage(crawl)
    # 3 + 1 + 7: neither the timeout of b.com nor visit_id -1 counts.
    assert [*coverage.loc["http_requests"]] == [11, 3, 1, 3, 1]
    assert coverage.loc["storage_changes", "sites with rows"] == 1


def test_doubtful_visits(tmp_path: Path, write: Write) -> None:
    silent = visit(3, "silent.com", *OK, requests=2)
    del silent["http_responses"]
    records = merge(
        visit(1, "null.com", *OK, ("CustomCommand", None)),
        visit(2, "nohistory.com"),
        silent,
        visit(4, "twice.com", *OK),
        visit(5, "twice.com", *OK),
        visit(6, "slowend.com", (GET, "ok"), (FINALIZE, "timeout")),
        {"incomplete_visits": [{"visit_id": 6}]},
    )
    crawl = load(write(tmp_path, [records]))

    assert crawl.visits.outcome.to_list() == [
        "error",
        "incomplete",
        "ok",
        "ok",
        "ok",
        "timeout",
    ]
    checks = quality.checks(crawl)
    assert checks["sites ok more than once"] == 1
    assert checks["sites ok with requests but no responses"] == 1


def test_read_table(tmp_path: Path, write: Write) -> None:
    crawl = load(write(tmp_path, CRAWL_A))

    requests = read_table(crawl, "http_requests", ["url"])
    assert requests.site_url.value_counts().to_dict() == {
        "https://onlya.com": 7,
        "https://a.com": 3,
        "https://b.com": 1,
    }
    with_id = read_table(crawl, "http_requests", ["visit_id", "url"])
    assert with_id.equals(requests)
    blocked = read_table(crawl, "http_requests", ["url"], keep=["blocked"])
    assert blocked.visit_id.to_list() == [13, 13]


def test_what_a_site_recorded(tmp_path: Path, write: Write) -> None:
    visits = load(write(tmp_path, CRAWL_A)).visits

    a = visits.loc[11]
    assert a["http_status"] == 200  # not the 301 before it
    assert a["third-party requests"] == 2
    assert a["third-party domains"] == 1  # two hosts of tracker.co.uk
    assert a["cookies"] == 2
    assert a["JS symbols"] == 2


def test_compare(tmp_path: Path, write: Write) -> None:
    a = final_visits(load(write(tmp_path / "a", CRAWL_A)))
    b = final_visits(load(write(tmp_path / "b", CRAWL_B)))

    changes = compare.outcome_changes(a, b)
    assert changes.loc["ok", "ok"] == 2
    assert changes.loc["ok", "timeout"] == 1
    assert changes.to_numpy().sum() == 6

    def requests(sites: pd.Index) -> list[object]:
        table = compare.compare_measures(
            compare.measures(a, sites), compare.measures(b, sites)
        )
        columns = ["A", "B", "log2 B/A", "log2 B/A low", "log2 B/A high"]
        return [*table.loc["http_requests", columns]]

    # a.com doubles, (7 + 1) / (3 + 1), and b.com does not change.
    both = pd.Index(["https://a.com", "https://b.com"])
    assert requests(both) == [4, 8, 0.5, 0, 1]
    # onlya.com went from 7 to a failure, log2(1 / 8), and three sites failed in both.
    assert requests(a.index)[:3] == pytest.approx([11, 8, (1 - 3) / 6])


def test_compare_without_storage_records(tmp_path: Path, write: Write) -> None:
    a = final_visits(load(write(tmp_path / "a", CRAWL_A)))
    crawl_b = load(write(tmp_path / "b", CRAWL_B))
    b = final_visits(crawl_b)
    table = compare.compare_measures(
        compare.measures(a, a.index), compare.measures(b, a.index)
    )
    assert [*table.loc["storage_changes", ["A", "B"]]] == [4, 0]
    assert [*quality.coverage(crawl_b).loc["storage_changes"]] == [0, 0, 0, 0, 0]


def test_symbols(tmp_path: Path, write: Write) -> None:
    a = load(write(tmp_path / "a", CRAWL_A))
    b = load(write(tmp_path / "b", CRAWL_B))
    final_a, final_b = final_visits(a), final_visits(b)
    matched = compare.match_symbols(
        compare.site_symbols(a, final_a, final_a.index),
        compare.site_symbols(b, final_b, final_a.index),
    )
    # The calls of the visits that timed out are not in there.
    assert compare.symbol_table(matched).to_dict("index") == {
        ("x", "get"): {"both": 2, "A only": 0, "B only": 0, "net": 0},
        ("y", "get"): {"both": 0, "A only": 2, "B only": 0, "net": -2},
        ("z", "get"): {"both": 0, "A only": 0, "B only": 1, "net": 1},
    }
    assert matched.calls_a.sum() == 5


def test_symbol_table_lists_only_what_occurred() -> None:
    def calls(*symbols: tuple[str, str]) -> pd.DataFrame:
        rows = [(1, "https://a.com", *symbol, 1) for symbol in symbols]
        columns = ["visit_id", "site_url", "symbol", "operation", "calls"]
        return pd.DataFrame(rows, columns=columns)

    a, b = calls(("x", "get"), ("y", "call")), calls(("x", "get"))
    table = compare.symbol_table(compare.match_symbols(a, b))
    assert table.to_dict("index") == {
        ("x", "get"): {"both": 1, "A only": 0, "B only": 0, "net": 0},
        ("y", "call"): {"both": 0, "A only": 1, "B only": 0, "net": -1},
    }


def test_noise_floor(tmp_path: Path, write: Write) -> None:
    a = load(write(tmp_path / "a", CRAWL_A))
    b = load(write(tmp_path / "b", CRAWL_B))
    again = load(write(tmp_path / "again", CRAWL_A_AGAIN))
    sites = pd.Index(["https://a.com", "https://b.com"])
    pairs = pd.DataFrame({"symbol": ["x", "y", "z"], "operation": "get"})
    ab = compare.differences(a, b, sites, pairs)
    floor = compare.differences(a, again, sites, pairs)

    # On a.com the requests double in B and halve in the second crawl of A.
    distance = compare.distance_table(ab, [floor]).loc["http_requests"]
    assert [*distance] == [0.5, 0.5, 0, 0, 0]
    shift = compare.shift_table(ab, [floor]).loc["http_requests"]
    assert [*shift] == [0.5, 0, 1, -0.5, -1, 0]
    # a.com: {x, y} against {x, z} shares 1 of 3, against {x} 1 of 2.
    assert ab["JS symbol set"].to_list() == pytest.approx([2 / 3, 0])
    assert floor["JS symbol set"].to_list() == pytest.approx([1 / 2, 0])

    outcome = compare.outcome_differences(a, b, final_visits(a).index)
    assert outcome.sum().to_dict() == {
        "ok": -1,
        "blocked": 0,
        "timeout": 1,
        "neterror": 0,
        "error": 0,
        "incomplete": 0,
    }


def _receiver_name(symbol: str, receiver: str | None) -> str:
    return f"{receiver}.{symbol}" if receiver else symbol


def test_rename_symbol(tmp_path: Path, write: Write) -> None:
    records = visit(1, "a.com", *OK, symbols=("x", "x", "y"))
    records["javascript"][0]["receiver"] = "Node"
    symbols = load(write(tmp_path, [records]), _receiver_name).symbols
    assert symbols.set_index("symbol").calls.to_dict() == {"Node.x": 1, "x": 1, "y": 1}


def test_cookies_of_older_crawls(tmp_path: Path) -> None:
    path = write_sqlite(tmp_path, CRAWL_B) / "0" / "crawl-data.sqlite"
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("DROP TABLE storage_changes")
        db.execute("CREATE TABLE javascript_cookies (visit_id, host, name, path)")
        db.executemany(
            "INSERT INTO javascript_cookies VALUES (31, 'a.com', ?, '/')",
            [("id",), ("id",), ("lang",)],
        )
    visits = load(path).visits
    assert visits.loc[31, "cookies"] == 2
    assert visits.loc[31, "javascript_cookies"] == 3
    assert "storage_changes" not in visits


def test_several_files(tmp_path: Path) -> None:
    write_sqlite(tmp_path, CRAWL_A)
    (tmp_path / "killed-at-start.sqlite").touch()
    with pytest.warns(UserWarning, match="has no tables"):
        assert len(load(tmp_path, jobs=2).visits) == 8

    merged = tmp_path / "merged.sqlite"
    merged.write_bytes((tmp_path / "0" / "crawl-data.sqlite").read_bytes())
    with pytest.warns(UserWarning), pytest.raises(ValueError, match="merged copy"):
        load(tmp_path)


def test_no_crawl(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load(tmp_path)
