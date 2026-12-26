from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from crawls import OK, TIMEOUT, visit, write_parquet, write_sqlite

from openwpm_utils import Crawl, compare, final_visits, load

SITES = pd.Index(["a.com", "b.com", "c.com", "d.com"])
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
    a, b = crawls
    final_a, final_b = final_visits(a), final_visits(b)

    changes = compare.outcome_changes(final_a, final_b)
    assert changes.loc["ok", "ok"] == 3
    assert changes.loc["timeout", "ok"] == 1
    assert changes.to_numpy().sum() == 4
    outcomes = compare.outcome_differences(a, b, SITES)
    assert [*outcomes.loc["d.com"]] == [1, 0, -1, 0, 0, 0]
    assert not outcomes.drop("d.com").any(axis=None)

    table = compare.compare_measures(
        compare.measures(final_a, SITES), compare.measures(final_b, SITES)
    )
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

    matched = compare.match_symbols(
        compare.site_symbols(a, final_a, SITES), compare.site_symbols(b, final_b, SITES)
    )
    symbols = compare.symbol_table(matched)
    assert symbols.index[0] == ("v", "get")  # the largest net difference
    assert symbols.to_dict("index") == {
        ("v", "get"): {"both": 0, "A only": 2, "B only": 0, "net": -2},
        ("x", "get"): {"both": 1, "A only": 0, "B only": 1, "net": 1},
        ("y", "get"): {"both": 0, "A only": 1, "B only": 1, "net": 0},
        ("q", "get"): {"both": 1, "A only": 0, "B only": 0, "net": 0},
    }


def test_differences(crawls: tuple[Crawl, Crawl]) -> None:
    pairs = pd.DataFrame({"symbol": ["x", "y"], "operation": "get"})
    differences = compare.differences(*crawls, SITES, pairs)
    names = ["http_requests", "JS symbol set", "shared JS symbols", "JS calls"]
    # a.com: {x, y} with 3 calls against {x} with 1; q and v are not among the pairs.
    expected = [
        [1, 1 / 2, np.log2(2 / 3), np.log2(2 / 4)],
        [0, 1, 1, 1],
        [0, 0, 0, 0],
        [1, 1, 1, 1],
    ]
    assert differences[names].to_numpy() == pytest.approx(np.array(expected))


def test_distance_and_shift() -> None:
    def crawl_pair(*head: int) -> pd.DataFrame:
        return pd.DataFrame({"n": [*head, *[0] * (20 - len(head))]})

    ab = crawl_pair(-8, 6, 2)
    # A floor of an older OpenWPM has a table that A and B do not both have.
    floors = [crawl_pair(4, -2), crawl_pair(0, 0, 0, -10).assign(old=1)]

    distance = compare.distance_table(ab, floors)
    assert distance.index.to_list() == ["n"]
    row = distance.loc["n"]
    assert [*row[["A-B", "floor 1", "floor 2"]]] == [16 / 20, 6 / 20, 10 / 20]
    # Excess per site: 8 - 4 / 2, 6 - 2 / 2, 2, -10 / 2.
    assert row["excess"] == pytest.approx((6 + 5 + 2 - 5) / 20)
    assert row["excess low"] < 0 < row["excess"] < row["excess high"]

    with pytest.raises(ValueError, match=r"floor 2 lacks \['new'\]"):
        compare.distance_table(ab.assign(new=1), [floors[0].assign(new=1), floors[1]])

    shift = compare.shift_table(ab, floors).loc["n"]
    assert [*shift[["A-B", "floor 1", "floor 2"]]] == [0, 2 / 20, -10 / 20]
