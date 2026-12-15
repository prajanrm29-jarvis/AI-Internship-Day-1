# Short Report – Food Delivery Exploratory Visualizations

## Objective
Explore a 30,000-record Food Delivery Tracker dataset and communicate operational patterns through clear visualizations.

## Findings to inspect
- The correlation heatmap shows pairwise linear associations among distance, preparation time, delivery time, order value and customer rating.
- Distribution curves reveal typical ranges and skewness in delivery time, travel distance, preparation duration and order value.
- The traffic-level box plot allows comparison of delivery-time medians and spread across low, medium and high traffic.
- The distance-versus-delivery scatter plot helps inspect whether longer journeys are associated with longer delivery durations and whether traffic groups differ.

## Scale and timing
The default run uses 30,000 records. Actual runtime is measured locally and written to `outputs/visualization_metrics.json`; it varies by hardware and software environment.

## Risks
- Synthetic records can create artificial patterns.
- Correlation does not prove causation.
- Missing values can affect the number of observations contributing to each chart.
- Dense scatter plots can obscure points; the project samples at most 3,000 points for that chart.

## Success metrics
- Four PNG charts are created.
- Correlation matrix is saved as CSV.
- Record count and runtime are saved as JSON.
- Tests verify chart creation and invalid-input handling.
- The full default dataset contains 30,000 records.

## Recommendation
Use the visuals as an exploratory baseline only. Validate patterns with authorized, anonymized production data and combine statistical findings with operational knowledge before changing delivery policies.
