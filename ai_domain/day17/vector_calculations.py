import json, time
from pathlib import Path
import numpy as np
import pandas as pd

def generate_matrix(n=25000, seed=42):
    if not isinstance(n, int) or n <= 0:
        raise ValueError("n must be a positive integer")
    rng = np.random.default_rng(seed)
    return np.column_stack([
        rng.uniform(.5, 18, n),
        rng.integers(5, 36, n),
        rng.integers(8, 61, n),
        rng.uniform(80, 1500, n)
    ]).astype(float)

def validate_matrix(a):
    a = np.asarray(a)
    if a.ndim != 2 or a.shape[1] != 4 or a.shape[0] == 0:
        raise ValueError("Expected a non-empty matrix with exactly four columns")
    if not np.isfinite(a).all() or (a < 0).any():
        raise ValueError("Matrix must contain finite non-negative values")
    return a

def calculate_vectors(a, distance_weight=1.0, time_weight=.25):
    a = validate_matrix(a)
    if distance_weight < 0 or time_weight < 0:
        raise ValueError("Weights cannot be negative")
    low = a.min(axis=0)
    span = a.max(axis=0) - low
    span[span == 0] = 1
    normalized = (a - low) / span
    weights = np.array([distance_weight, time_weight, time_weight, 0.0])
    scores = normalized @ weights
    return normalized, scores, a.mean(axis=0), a.sum(axis=1)

def main():
    cfg = json.loads(Path("config.json").read_text())
    start = time.perf_counter()
    matrix = generate_matrix(cfg["record_count"], cfg["random_seed"])
    normalized, scores, means, totals = calculate_vectors(matrix, cfg["distance_weight"], cfg["time_weight"])
    elapsed = time.perf_counter() - start
    out = Path(cfg["output_dir"]); out.mkdir(exist_ok=True)
    pd.DataFrame({"distance_km":matrix[:,0],"prep_minutes":matrix[:,1],"travel_minutes":matrix[:,2],"order_value":matrix[:,3],"weighted_score":scores,"row_total":totals}).to_csv(out / "vector_results.csv", index=False)
    print("Matrix shape:", matrix.shape); print("Column means:", means)
    print(f"Runtime: {elapsed:.4f} seconds")
if __name__ == "__main__":
    main()
