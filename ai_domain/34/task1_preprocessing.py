"""Day 34 Task 1: Pandas preprocessing for an event ticket booking portal."""
from pathlib import Path
import json
import time
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent
CONFIG = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
DATA_DIR = ROOT / CONFIG["data_dir"]
OUT_DIR = ROOT / CONFIG["output_dir"]


def create_sample_data(rows=110_000, seed=42):
    rng = np.random.default_rng(seed)
    events = np.array(["Concert", "Sports", "Theatre", "Workshop"])
    cities = np.array(["Chennai", "Bengaluru", "Hyderabad", "Mumbai"])
    df = pd.DataFrame({
        "booking_id": np.arange(1, rows + 1),
        "event_type": rng.choice(events, rows),
        "city": rng.choice(cities, rows),
        "ticket_price": rng.normal(850, 260, rows).clip(100, 3000).round(2),
        "tickets": rng.integers(1, 6, rows),
        "days_before_event": rng.integers(0, 91, rows),
        "attended": rng.choice(["Yes", "No"], rows, p=[0.82, 0.18])
    })
    # Add controlled missing values and a few outliers for cleaning practice.
    missing_idx = rng.choice(rows, size=max(1, rows // 100), replace=False)
    df.loc[missing_idx, "city"] = np.nan
    outlier_idx = rng.choice(rows, size=max(1, rows // 500), replace=False)
    df.loc[outlier_idx, "ticket_price"] = 15000
    return df


def preprocess_data(df):
    required = {"booking_id", "event_type", "city", "ticket_price",
                "tickets", "days_before_event", "attended"}
    missing_cols = required - set(df.columns)
    if missing_cols:
        raise ValueError(f"Missing required columns: {sorted(missing_cols)}")

    clean = df.copy()
    clean = clean.drop_duplicates(subset=["booking_id"])
    clean["city"] = clean["city"].fillna("Unknown")
    clean["event_type"] = clean["event_type"].fillna("Unknown")
    clean["attended"] = clean["attended"].fillna("Unknown")

    # IQR-based clipping limits extreme ticket prices without deleting rows.
    q1, q3 = clean["ticket_price"].quantile([0.25, 0.75])
    iqr = q3 - q1
    lower, upper = max(0, q1 - 1.5 * iqr), q3 + 1.5 * iqr
    clean["ticket_price"] = clean["ticket_price"].clip(lower, upper)

    clean["booking_value"] = clean["ticket_price"] * clean["tickets"]
    categorical = ["event_type", "city", "attended"]
    encoded = pd.get_dummies(clean, columns=categorical, dtype=int)
    return clean, encoded


def main():
    OUT_DIR.mkdir(exist_ok=True)
    DATA_DIR.mkdir(exist_ok=True)
    input_path = DATA_DIR / "bookings.csv"
    start = time.perf_counter()
    raw = pd.read_csv(input_path) if input_path.exists() else create_sample_data(
        CONFIG["record_count"], CONFIG["random_seed"]
    )
    clean, encoded = preprocess_data(raw)
    feature_cols = [c for c in encoded.columns if c != "booking_id"]
    X = encoded[feature_cols]
    y = (clean["attended"] == "Yes").astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=CONFIG["test_size"],
        random_state=CONFIG["random_seed"], stratify=y
    )
    clean.to_csv(OUT_DIR / "cleaned_bookings.csv", index=False)
    encoded.to_csv(OUT_DIR / "encoded_bookings.csv", index=False)
    X_train.to_csv(OUT_DIR / "X_train.csv", index=False)
    X_test.to_csv(OUT_DIR / "X_test.csv", index=False)
    y_train.to_csv(OUT_DIR / "y_train.csv", index=False)
    y_test.to_csv(OUT_DIR / "y_test.csv", index=False)
    elapsed = time.perf_counter() - start
    report = {
        "input_records": int(len(raw)),
        "cleaned_records": int(len(clean)),
        "encoded_columns": int(encoded.shape[1]),
        "train_records": int(len(X_train)),
        "test_records": int(len(X_test)),
        "elapsed_seconds": round(elapsed, 4)
    }
    (OUT_DIR / "preprocessing_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
