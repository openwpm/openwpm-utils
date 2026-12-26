import numpy as np
import pandas as pd
import pytest

from openwpm_utils import script_urls, site_mean
from openwpm_utils._records import third_parties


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


def test_script_urls() -> None:
    frames = {
        "get@https://cdn.net/npm/lib@1.2.3/x.js:10:5": "https://cdn.net/npm/lib@1.2.3/x.js",
        "anonymous@https://w3.org/a.js line 5 > eval:1:2": "https://w3.org/a.js",
        "async*run@http://[::1]:8000/b.js:3:4": "http://[::1]:8000/b.js",
        "@https://site.com:7:8": "https://site.com",
        "get@https://cdn.net/bundle:123:10:5": "https://cdn.net/bundle:123",
        # Again: the script that started the call has to stay the last one.
        "@https://w3.org/a.js:1:1": "https://w3.org/a.js",
    }
    assert script_urls("\n".join(frames)) == list(frames.values())
    assert script_urls("") == script_urls(None) == []
    assert pd.Series([float("nan")]).map(script_urls).to_list() == [[]]


def test_site_mean() -> None:
    # Skewed as crawls are. 2.5 % and 97.5 % quantiles of 2,000 seeded resamples.
    skewed = pd.Series([0] * 15 + [1] * 8 + [2, 3, 5, 8, 20, 40, 100])
    assert site_mean(skewed) == pytest.approx((6.2, 0.9325, 13.7333), abs=1e-4)
    few = pytest.approx((8 / 19, np.nan, np.nan), nan_ok=True)
    assert site_mean(skewed[4:23]) == few
    with pytest.raises(ValueError, match="1 of 30 sites have no value"):
        site_mean(skewed.where(skewed < 100))
    with pytest.raises(ValueError, match="several entries for a site"):
        site_mean(pd.concat([skewed, skewed]))


def test_site_mean_with_weights() -> None:
    # 1 of 10 rows on 19 sites, all of the 810 rows on one: it is in 64 % of resamples.
    shares = site_mean(pd.Series([1] * 19 + [810]), pd.Series([10] * 19 + [810]))
    assert shares == pytest.approx((829 / 1000, 0.1, 0.9412), abs=1e-4)
    with pytest.raises(ValueError, match="needs a value for the same sites"):
        site_mean(pd.Series([1] * 20), pd.Series([10] * 20)[::-1])
    with pytest.raises(ValueError, match="needs a value for the same sites"):
        site_mean(pd.Series([1, 2]), pd.Series([10, np.nan]))
    no_rows = pd.Series([0] * 20)
    assert site_mean(no_rows, no_rows) == pytest.approx((np.nan,) * 3, nan_ok=True)
