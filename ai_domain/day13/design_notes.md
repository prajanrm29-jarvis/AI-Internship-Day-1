# Design Notes – Task 2

## Architecture
- `config.json` controls record count, random seed, and output path.
- `app.py` generates arrays, validates them, and performs NumPy calculations.
- The notebook explains each calculation and measures runtime.
- Pytest covers expected outputs and invalid inputs.

## NumPy operations
- Element-wise multiplication calculates inventory value.
- Vector normalization scales prices.
- Matrix multiplication applies a linear transformation.
- Dot product computes weighted feature scores.
- Reshape and mean demonstrate multidimensional array operations.

## Validation
Arrays must have compatible dimensions and lengths. Inputs must be non-empty, finite where applicable, and non-negative for prices and quantities.

## Performance
Vectorized NumPy operations are measured using `time.perf_counter()`. Actual runtime is hardware-dependent.

## Limitations
Generated sample data and illustrative feature weights are used. This is not a production recommendation engine.

## Future work
Compare vectorized calculations with loops and evaluate larger datasets.
