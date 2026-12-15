import json, time
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error
from data_generator import make_food_delivery_data

NUMERIC = ["distance_km", "prep_time_min", "delivery_time_min", "order_value_inr"]
CATEGORICAL = ["city", "zone", "weather", "vehicle", "payment_method", "traffic_level"]
TARGET = "customer_rating"

def validate_frame(df):
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame")
    required = set(NUMERIC + CATEGORICAL + [TARGET])
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    if len(df) == 0:
        raise ValueError("Input dataset is empty")

def clip_outliers_iqr(df, columns, factor=1.5):
    result = df.copy()
    for col in columns:
        q1, q3 = result[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        result[col] = result[col].clip(q1-factor*iqr, q3+factor*iqr)
    return result

def prepare_data(df, test_size=0.2, random_state=42, iqr_factor=1.5):
    validate_frame(df)
    work = df.copy()
    work = clip_outliers_iqr(work, ["distance_km", "prep_time_min", "delivery_time_min", "order_value_inr"], iqr_factor)
    X = work[NUMERIC + CATEGORICAL]
    y = work[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y.fillna(-1)
    )
    numeric_pipe = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
    categorical_pipe = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                                  ("encoder", OneHotEncoder(handle_unknown="ignore"))])
    transformer = ColumnTransformer([("num", numeric_pipe, NUMERIC), ("cat", categorical_pipe, CATEGORICAL)])
    X_train_ready = transformer.fit_transform(X_train)
    X_test_ready = transformer.transform(X_test)
    y_train = y_train.fillna(y_train.median())
    y_test = y_test.fillna(y_train.median())
    return X_train_ready, X_test_ready, y_train, y_test, transformer, work

def main():
    start = time.perf_counter()
    cfg = json.loads(Path("config.json").read_text())
    df = make_food_delivery_data(cfg["n_records"])
    X_train, X_test, y_train, y_test, transformer, cleaned = prepare_data(
        df, cfg["test_size"], cfg["random_state"], cfg["outlier_iqr_factor"])
    Path("outputs").mkdir(exist_ok=True)
    pd.DataFrame({"split":["train","test"],"rows":[X_train.shape[0],X_test.shape[0]],
                  "encoded_features":[X_train.shape[1],X_test.shape[1]]}).to_csv("outputs/split_summary.csv", index=False)
    cleaned.to_csv("outputs/cleaned_food_delivery.csv", index=False)
    elapsed = time.perf_counter()-start
    Path("outputs/run_metrics.json").write_text(json.dumps({
        "records":len(df),"train_rows":X_train.shape[0],"test_rows":X_test.shape[0],
        "encoded_features":X_train.shape[1],"runtime_seconds":round(elapsed,3)
    }, indent=2))
    print(f"Processed {len(df):,} records in {elapsed:.3f} seconds")
    print(f"Train: {X_train.shape[0]:,}; test: {X_test.shape[0]:,}; encoded features: {X_train.shape[1]}")
if __name__ == "__main__":
    main()
