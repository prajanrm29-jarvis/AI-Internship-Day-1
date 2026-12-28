# Design notes
- Synthetic data is generated with NumPy and stored in a Pandas DataFrame.
- Four charts show category counts, salary distribution, group averages, and numeric correlations.
- Matplotlib uses the non-interactive Agg backend so the script works from a terminal.
- Every figure is saved and closed to avoid unnecessary memory use.
- The correlation heatmap is descriptive and does not imply causation.
