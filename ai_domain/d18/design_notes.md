# Design Notes
- **Scale:** 30,000 rows generated deterministically.
- **Exploration:** Pearson correlation, histograms with KDE curves, grouped box plot and sampled scatter plot.
- **Performance:** scatter plot is limited to a reproducible sample of 3,000 records for readability; summary calculations use all records.
- **Missing values:** charts that require numeric values omit missing values; missing-value count is reported.
- **Reproducibility:** random seed is stored in config; all chart outputs are saved to disk.
- **Limitations:** synthetic data and correlation do not establish causal effects. KDE curves are visual estimates.
- **Next improvements:** use real anonymized operational data, add confidence intervals, segment by city and time of day, and track changes over time.
