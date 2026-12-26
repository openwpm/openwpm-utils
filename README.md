# openwpm-utils

Load data recorded by [OpenWPM](https://github.com/openwpm/OpenWPM) into pandas, check the
quality of a crawl and compare crawls.

    pip install openwpm-utils

A crawl is a SQLite file, a Parquet directory, or a directory with several of either.

```python
from openwpm_utils import load, read_table
from openwpm_utils.quality import checks, outcome_table

crawl = load("datadir/crawl-data.sqlite")
print(outcome_table(crawl), checks(crawl))
requests = read_table(crawl, "http_requests", ["url", "resource_type"])
```

`read_table` leaves out failed visits and counts a site once if it was visited several times.

- `openwpm_utils`: `load`, `final_visits`, `read_table`, `script_urls`, `header_values`,
  `log2_ratio`, `site_mean`
- `openwpm_utils.quality`: which visits failed, were retried or recorded nothing
- `openwpm_utils.compare`: differences between two crawls, and whether they exceed chance
- `openwpm_utils.content`: page content from LevelDB. Install `openwpm-utils[leveldb]`; for
  Python 3.13 or newer get `plyvel` from conda-forge

The scripts in OpenWPM's `analysis` directory show how to use them.

## Development

    uv run --group test pytest
    uv run --group lint ruff check
    uv run --group lint ruff format
    uv run --group lint mypy

To release, set `__version__`, add a section to `CHANGELOG.md`, and push the tag `vX.Y.Z`.
