# Design Notes
- Uses 10,000 reproducible synthetic product records or an existing `data/products.csv`.
- Produces a numeric correlation heatmap, category price distributions, price-versus-estimated-sales scatter plot, category average-sales bar chart, and correlation CSV.
- Validates required columns, non-empty input, and finite numeric values.
- Runtime is measured with `time.perf_counter()` and written to `output/run_metrics.json`.
- Trade-offs: correlation is descriptive, not causal; scatter points can overlap; histogram shape depends on bin count. Synthetic data does not represent real customer behaviour.
- Next: use validated business data, document metric units, and compare product performance over time.
