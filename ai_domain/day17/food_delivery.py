import json, time
from pathlib import Path
import numpy as np
import pandas as pd

def create_orders(n=25000, seed=42):
    if not isinstance(n, int) or n <= 0:
        raise ValueError("n must be a positive integer")
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "order_id": np.arange(1, n + 1),
        "distance_km": np.round(rng.uniform(.5, 18, n), 2),
        "prep_minutes": rng.integers(5, 36, n),
        "delivery_minutes": rng.integers(8, 61, n),
        "order_value": np.round(rng.uniform(80, 1500, n), 2),
        "status": rng.choice(["Delivered", "Delayed", "Cancelled"], n, p=[.82, .13, .05])
    })

def validate_orders(df):
    required = {"order_id","distance_km","prep_minutes","delivery_minutes","order_value","status"}
    if df.empty or not required.issubset(df.columns):
        raise ValueError("Orders must be non-empty and include all required columns")
    if df[list(required - {"order_id","status"})].isna().any().any():
        raise ValueError("Numeric order values cannot be missing")
    if (df[["distance_km","prep_minutes","delivery_minutes","order_value"]] < 0).any().any():
        raise ValueError("Measurements cannot be negative")
    return True

def main():
    cfg = json.loads(Path("config.json").read_text())
    start = time.perf_counter()
    df = create_orders(cfg["record_count"], cfg["random_seed"])
    validate_orders(df)
    summary = df[["distance_km","prep_minutes","delivery_minutes","order_value"]].mean().round(2)
    elapsed = time.perf_counter() - start
    out = Path(cfg["output_dir"]); out.mkdir(exist_ok=True)
    df.to_csv(out / "food_delivery_orders.csv", index=False)
    summary.to_csv(out / "summary.csv")
    print("Records:", len(df)); print(summary)
    print(f"Runtime: {elapsed:.4f} seconds")
if __name__ == "__main__":
    main()
