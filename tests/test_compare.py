from pathlib import Path

import numpy as np
import pytest
from crawls import OK, TIMEOUT, Records, visit, write_parquet, write_sqlite

from openwpm_utils import Comparison, Crawl, load

NAN = float("nan")


@pytest.fixture(params=[write_sqlite, write_parquet])
def crawls(request: pytest.FixtureRequest, tmp_path: Path) -> tuple[Crawl, Crawl]:
    a = request.param(
        tmp_path / "a",
        visit(1, "a.com", *OK, requests=3, symbols="xxyq"),
        visit(2, "b.com", *OK, requests=1, symbols="v"),
        visit(3, "c.com", *OK, requests=7, symbols="v"),
        visit(4, "d.com", *TIMEOUT, requests=5, symbols="x"),
        visit(5, "only-in-a.com", *OK, requests=1),
    )
    b = request.param(
        tmp_path / "b",
        visit(11, "a.com", *OK, requests=7, symbols="xqq"),
        visit(12, "b.com", *OK, requests=1, symbols="y"),
        visit(13, "c.com", *OK, requests=7),
        visit(14, "d.com", *OK, requests=1, symbols="x"),
    )
    return load(a), load(b)


def test_compare(crawls: tuple[Crawl, Crawl]) -> None:
    comparison = Comparison(*crawls)
    assert [*comparison.sites] == ["a.com", "b.com", "c.com", "d.com"]
    assert [*comparison.ok] == ["a.com", "b.com", "c.com"]

    changes = comparison.outcome_changes()
    assert changes.loc["ok", "ok"] == 3
    assert changes.loc["timeout", "ok"] == 1
    assert changes.to_numpy().sum() == 4

    table = comparison.measures()
    # The requests of the timeout do not count: log2((1 + 1) / (0 + 1)).
    assert dict(table.loc["http_requests"]) == pytest.approx(
        {
            "A": 11,
            "B": 16,
            "B/A": 16 / 11,
            "log2 B/A": (1 + 0 + 0 + 1) / 4,
            "log2 B/A low": NAN,
            "log2 B/A high": NAN,
            "sites A more": 0,
            "equal": 2,
            "sites B more": 2,
        },
        nan_ok=True,
    )
    assert [*table.loc["storage_changes", ["A", "B"]]] == [0, 0]

    triples = comparison.triples.set_index(["site_url", "symbol"])
    names = ["calls_a", "calls_b", "both", "A only", "B only"]
    assert [*triples.loc[("a.com", "x"), names]] == [2, 1, True, False, False]
    assert [*triples.loc[("d.com", "x"), names]] == [0, 1, False, False, True]
    symbols = comparison.symbols()
    assert symbols.index[0] == ("v", "get")  # the largest net difference
    assert symbols.to_dict("index") == {
        ("v", "get"): {"both": 0, "A only": 2, "B only": 0, "net": -2},
        ("x", "get"): {"both": 1, "A only": 0, "B only": 1, "net": 1},
        ("y", "get"): {"both": 0, "A only": 1, "B only": 1, "net": 0},
        ("q", "get"): {"both": 1, "A only": 0, "B only": 0, "net": 0},
    }


def test_sites(crawls: tuple[Crawl, Crawl]) -> None:
    some = Comparison(*crawls, sites=["d.com", "a.com", "d.com"])
    assert [*some.sites] == ["a.com", "d.com"]
    assert [*some.measures().loc["http_requests", ["A", "B"]]] == [3, 8]
    assert [*some.symbols().index.get_level_values("symbol")] == ["x", "y", "q"]
    with pytest.raises(ValueError, match=r"every crawl: only-in-a\.com$"):
        Comparison(*crawls, sites=["a.com", "only-in-a.com"])
    with pytest.raises(ValueError, match="no site"):
        Comparison(*crawls, sites=[])


def test_noise(tmp_path: Path) -> None:
    def crawl(first_id: int, *head: Records) -> Crawl:
        """20 sites, 0 to 19; those not in ``head`` record nothing."""
        ids = range(first_id + len(head), first_id + 20)
        rest = [visit(i, f"{i % 100:02}", *OK) for i in ids]
        return load(write_sqlite(tmp_path / f"{first_id}.sqlite", *head, *rest))

    a = crawl(
        100,
        visit(100, "00", *OK, requests=3, symbols="xxyq"),
        visit(101, "01", *OK, symbols="x"),
        visit(102, "02", *TIMEOUT, requests=9),
    )
    b = crawl(
        200,
        visit(200, "00", *OK, requests=15, symbols="xz"),
        visit(201, "01", *OK, requests=1, symbols="y"),
        visit(202, "02", *OK, requests=1),
    )
    a2 = crawl(300, visit(300, "00", *OK, requests=1, symbols="xy"))
    b2 = crawl(400, visit(400, "00", *OK, requests=15, symbols="xy"))

    distance, shift = Comparison(a, b, [(a, a2), (b, b2)]).noise()
    # Requests: A-B 2, 1, 1; floor 1 -1, 0, 0; floor 2 0, -1, -1.
    row = distance.loc["http_requests"]
    assert [*row[["A-B", "floor 1", "floor 2"]]] == [4 / 20, 1 / 20, 2 / 20]
    assert row["excess"] == pytest.approx((1.5 + 0.5 + 0.5) / 20)
    assert row["excess low"] < row["excess"] < row["excess high"]
    names = ["A-B", "floor 1", "floor 2"]
    assert [*shift.loc["http_requests", names]] == [4 / 20, -1 / 20, -2 / 20]
    assert [*distance.loc["timeout", names]] == [1 / 20, 1 / 20, 0]
    assert [*shift.loc["ok", names]] == [1 / 20, 1 / 20, 0]

    # Every crawl recorded x and y. 00: {x, y} with 3 calls against {x} with 1.
    assert [*distance.loc["JS pair set", names]] == pytest.approx(
        [(1 / 2 + 1) / 20, 1 / 20, (1 / 2 + 1) / 20]
    )
    assert [*shift.loc["shared JS pairs", names]] == pytest.approx(
        [np.log2(2 / 3) / 20, -1 / 20, (np.log2(3 / 2) - 1) / 20]
    )
    assert shift.loc["JS calls", "A-B"] == pytest.approx(-1 / 20)
    assert "JS pair set" not in shift

    silent = crawl(500)
    distance, _ = Comparison(a, silent, [(a, a2)]).noise()
    assert not [name for name in distance.index if "JS" in name]
    with pytest.raises(ValueError, match="without floors"):
        Comparison(a, b).noise()
    with pytest.raises(ValueError, match="not the same one twice"):
        Comparison(a, b, [(a, a)])


def test_different_names(tmp_path: Path) -> None:
    path = write_sqlite(tmp_path / "a.sqlite", visit(1, "a.com", *OK, symbols="x"))
    renamed = load(path, lambda symbol, _: symbol.upper())
    with pytest.raises(ValueError, match="same rename_symbol"):
        Comparison(load(path), renamed)
    assert [*Comparison(renamed, renamed).symbols().index] == [("X", "get")]
