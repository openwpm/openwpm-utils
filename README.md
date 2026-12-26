# openwpm-utils

Load data recorded by [OpenWPM](https://github.com/openwpm/OpenWPM) into pandas, check the
quality of a crawl and compare crawls.

    pip install openwpm-utils

A crawl is a SQLite file, a Parquet directory, or a directory with several of either.
Wait until it has ended, or load a copy: while a file is read, OpenWPM cannot write to it
and may lose records. Crawls made before OpenWPM v0.10 are not supported.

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

- `openwpm_utils`: `load`, `final_visits`, `read_table`, `script_urls`, `site_mean`
- `openwpm_utils.quality`: which visits failed, were retried or recorded nothing
- `openwpm_utils.compare`: differences between two crawls, and whether they exceed chance

The scripts in OpenWPM's `analysis` directory show how to use them.

## Development

    uv run --group test pytest
    uv run --group lint ruff check
    uv run --group lint ruff format
    uv run --group lint mypy

To release, set `__version__`, add a section to `CHANGELOG.md`, and push the tag `vX.Y.Z`.
