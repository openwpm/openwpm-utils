# Changelog

## 0.3.0

Rewritten for pandas and the current OpenWPM schema. Nothing of 0.2.0 can be imported
under its old name.

- `load`, `final_visits` and `read_table` replace `dataquality`, `S3Dataset.read_table` and
  the queries by visit. Crawls are read from SQLite files and Parquet directories.
- New: `quality` and `compare`.
- `records.script_urls` and `records.header_values` replace the call stack and cookie header
  helpers of `analysis`.
- `content.read_content` replaces the LevelDB functions of `database`.
- Removed: `blocklist`, `s3`, `domain` and everything that needs Spark. Use
  [domain-utils](https://pypi.org/project/domain-utils/) for `domain`.
- Python 3.11 or newer.
