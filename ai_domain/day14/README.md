# Day 14 – Task 2: Exploratory Data Visualizations
## E-commerce Product Catalogue
Creates correlation plots, a feature heatmap, distribution curves, and saved charts for 10,000 catalogue records.

## One-command run
```bash
python -m pip install -r requirements.txt
python app.py
```
First run creates `data/products.csv`. Change record count, seed, and paths in `config.json`.

## Outputs
`output/correlation_heatmap.png`, `output/price_distribution.png`, `output/price_vs_sales.png`, `output/category_sales.png`, `output/correlation_matrix.csv`, and `output/run_metrics.json`.

## Timing
Elapsed time is measured with `time.perf_counter()` and saved to `output/run_metrics.json`. Run locally and copy the exact `runtime_seconds` value here: **[fill in] seconds**.

## Tests
```bash
pytest -v
```
GitHub Actions runs tests on every push and pull request. See `design_notes.md` and `trade_offs_report.md`.
