# Changelog

## 0.3.0

Rewritten for pandas and the current OpenWPM schema. Nothing of 0.2.0 can be imported
under its old name.

- `load`, `final_visits` and `read_table` replace `dataquality`, `S3Dataset.read_table` and
  the queries by visit. Crawls are read from local SQLite files and Parquet directories,
  not from S3.
- New: `quality`, `Comparison` and `site_mean`.
- `script_urls` replaces the call stack helpers of `analysis`.
- Removed: `blocklist`, `s3`, `domain`, the LevelDB functions of `database`, the cookie
  header helpers of `analysis` and everything that needs Spark. Use
  [domain-utils](https://pypi.org/project/domain-utils/) for `domain`.
- Python 3.11 or newer.
