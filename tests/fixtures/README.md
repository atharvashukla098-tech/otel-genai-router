# Test fixtures

`synthetic_raw_runs.jsonl` is made-up data in the `raw_runs.jsonl` row format, used only to
test `analyze.py` and `make_charts.py`. It contains no API results. Every row has
`"fixture": true`, and charts built from it carry a "SYNTHETIC FIXTURE" watermark. The analysis
and chart scripts refuse to write fixture output into `artifacts/`.
