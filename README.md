# openwpm-utils

Load data recorded by [OpenWPM](https://github.com/openwpm/OpenWPM) into pandas, check the
quality of a crawl and compare crawls.

    pip install git+https://github.com/openwpm/openwpm-utils

A crawl is a SQLite file, a Parquet directory, or a directory with several of either.
Load it after the crawl has ended. Crawls made before OpenWPM v0.14 are not supported.

```python
from openwpm_utils import final_visits, load, read_table, site_mean
from openwpm_utils.quality import checks, outcome_table

crawl = load("datadir/crawl-data.sqlite")
print(outcome_table(crawl), checks(crawl))
requests = read_table(crawl, "http_requests", ["url", "resource_type"])
```

`read_table` leaves out failed visits and keeps one visit per site. A site without rows is
not in it. Before you average over sites, add those as 0:

```python
final = final_visits(crawl)
ok = final.index[final.outcome == "ok"]
images = requests[requests.resource_type == "image"]
print(site_mean(images.groupby("site_url").size().reindex(ok, fill_value=0)))
```

`Comparison` pairs two crawls by site. It works out the sites that both visited, and raises
if you ask for one that they did not:

```python
from openwpm_utils import Comparison

a, b, a2, b2 = (load(f"datadir/{name}.sqlite") for name in ("a", "b", "a2", "b2"))
everywhere = Comparison(a, b)  # a site that failed counts as 0
print(everywhere.outcome_changes(), everywhere.measures(), everywhere.symbols())
print(Comparison(a, b, sites=everywhere.ok).measures())  # only sites ok in both
```

Pages change between visits, so two crawls always differ. To tell a difference from chance,
crawl both configurations twice:

```python
distance, shift = Comparison(a, b, floors=[(a, a2), (b, b2)]).noise()
```

`openwpm_utils.quality` shows which visits failed, were retried or recorded nothing. The
scripts in OpenWPM's `analysis` directory use all of this.

## Development

    uv run --group test pytest
    uv run --group lint ruff check
    uv run --group lint ruff format
    uv run --group lint mypy

To release, set `__version__`, add a section to `CHANGELOG.md`, and push the tag `vX.Y.Z`.
