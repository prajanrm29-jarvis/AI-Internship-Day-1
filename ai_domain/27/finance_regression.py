import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split


def generate_finance_data(n_records=75000, random_state=42):
    if not isinstance(n_records, int) or n_records < 100:
        raise ValueError("n_records must be an integer of at least 100")
    rng = np.random.default_rng(random_state)
    income = rng.normal(55000, 12000, n_records).clip(15000, 120000)
    rent = rng.normal(14000, 4000, n_records).clip(3000, 30000)
    groceries = rng.normal(7000, 2200, n_records).clip(1000, 16000)
    transport = rng.normal(3500, 1500, n_records).clip(300, 9000)
    utilities = rng.normal(2500, 700, n_records).clip(500, 5000)
    entertainment = rng.normal(3000, 1800, n_records).clip(0, 10000)
    previous_month_expense = rent + groceries + transport + utilities + entertainment
    noise = rng.normal(0, 900, n_records)
    monthly_expense = (previous_month_expense * 0.45 + rent * 0.2 +
                       groceries * 0.15 + transport * 0.1 +
                       utilities * 0.1 + entertainment * 0.1 + noise).clip(1000)
    return pd.DataFrame({
        "monthly_income": income,
        "rent": rent,
        "groceries": groceries,
        "transport": transport,
        "utilities": utilities,
        "entertainment": entertainment,
        "previous_month_expense": previous_month_expense,
        "monthly_expense": monthly_expense
    })


def train_and_evaluate(df, test_size=0.2, random_state=42):
    required = {
        "monthly_income", "rent", "groceries", "transport",
        "utilities", "entertainment", "previous_month_expense",
        "monthly_expense"
    }
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame")
    if not required.issubset(df.columns):
        raise ValueError("Dataset is missing required columns")
    if df.empty or df[list(required)].isna().any().any():
        raise ValueError("Dataset must be non-empty and contain no missing values")
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1")

    features = [
        "monthly_income", "rent", "groceries", "transport",
        "utilities", "entertainment", "previous_month_expense"
    ]
    X = df[features]
    y = df["monthly_expense"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    model = LinearRegression()
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    metrics = {
        "mae": float(mean_absolute_error(y_test, predictions)),
        "mse": float(mean_squared_error(y_test, predictions)),
        "rmse": float(np.sqrt(mean_squared_error(y_test, predictions))),
        "r2": float(r2_score(y_test, predictions)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test))
    }
    return model, metrics, y_test.reset_index(drop=True), pd.Series(predictions)


def run(config_path="config.json"):
    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    start = time.perf_counter()
    df = generate_finance_data(config["n_records"], config["random_state"])
    data_seconds = time.perf_counter() - start

    start = time.perf_counter()
    model, metrics, actual, predicted = train_and_evaluate(
        df, config["test_size"], config["random_state"]
    )
    training_seconds = time.perf_counter() - start

    metrics["records"] = len(df)
    metrics["data_generation_seconds"] = round(data_seconds, 4)
    metrics["training_evaluation_seconds"] = round(training_seconds, 4)
    pd.DataFrame({"actual_expense": actual, "predicted_expense": predicted}).to_csv(
        output_dir / "predictions.csv", index=False
    )
    df.head(1000).to_csv(output_dir / "sample_finance_data.csv", index=False)
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
