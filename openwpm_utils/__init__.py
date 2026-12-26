"""Load OpenWPM crawls into pandas, check their quality and compare them."""

from openwpm_utils._compare import Comparison
from openwpm_utils._crawl import Crawl, final_visits, load, read_table
from openwpm_utils._records import script_urls
from openwpm_utils._stats import site_mean

__version__ = "0.3.0"

__all__ = [
    "Comparison",
    "Crawl",
    "final_visits",
    "load",
    "read_table",
    "script_urls",
    "site_mean",
]
