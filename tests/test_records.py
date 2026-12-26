from pathlib import Path

import pandas as pd
import pytest

from openwpm_utils import header_values, script_urls, site_mean
from openwpm_utils.records import third_parties


def test_third_parties() -> None:
    page = "https://www.example.co.uk/"
    urls = {
        "https://cdn.example.co.uk/x": None,
        "https://other.co.uk:8443/x?u=https://example.co.uk": "other.co.uk",
        "https://user@a.github.io/": "a.github.io",
        "https://github.io/": "github.io",
        "http://127.0.0.1/": "127.0.0.1",
        "http://[::1]:80/": "[::1]",
        "data:image/png;base64,AA": None,
    }
    requests = pd.DataFrame({"visit_id": 1, "url": list(urls), "top_level_url": page})
    assert third_parties(requests).domain.to_list() == [d for d in urls.values() if d]

    requests["top_level_url"] = None
    assert third_parties(requests).empty


def test_header_values() -> None:
    headers = '[["Set-Cookie", "a=1"], ["date", "x"], ["set-cookie", "b=2"]]'
    assert header_values(headers, "set-cookie") == ["a=1", "b=2"]
    assert header_values(headers, "Cookie") == []
    assert header_values(None, "Cookie") == []


def test_script_urls() -> None:
    stack = "\n".join(
        [
            "get@https://cdn.net/npm/lib@1.2.3/x.js:10:5",
            "@https://cdn.net/npm/lib@1.2.3/x.js:1:1",
            "anonymous@https://w3.org/a.js line 5 > eval:1:2",
            "async*run@http://[::1]:8000/b.js:3:4",
            "@https://site.com:7:8",
            "get@https://cdn.net/bundle:123:10:5",
        ]
    )
    assert script_urls(stack) == [
        "https://cdn.net/npm/lib@1.2.3/x.js",
        "https://w3.org/a.js",
        "http://[::1]:8000/b.js",
        "https://site.com",
        "https://cdn.net/bundle:123",
    ]
    assert script_urls("") == script_urls(None) == []


def test_site_mean_resamples_sites() -> None:
    assert site_mean(pd.Series([0, 1])) == (0.5, 0, 1)
    # 10 of 100 rows. A resample holds one site twice, or both: 1/1, 9/99 or 10/100.
    assert site_mean(pd.Series([1, 9]), pd.Series([1, 99])) == pytest.approx(
        (0.1, 9 / 99, 1)
    )


def test_read_content(tmp_path: Path) -> None:
    plyvel = pytest.importorskip("plyvel")
    from openwpm_utils.content import read_content

    # As OpenWPM's LevelDbProvider writes it.
    db = plyvel.DB(str(tmp_path / "db"), create_if_missing=True, compression="snappy")
    db.put(b"abc", b"\x00script")
    db.close()
    assert read_content(tmp_path / "db", ["abc", "missing"]) == {"abc": b"\x00script"}
