
import time
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline


NUMERIC_COLUMNS = [
    "age",
    "wait_days",
    "appointment_duration"
]

CATEGORICAL_COLUMNS = [
    "department",
    "appointment_type"
]

TARGET_COLUMN = "no_show"


def validate_data(data):
    if not isinstance(data, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame")

    if data.empty:
        raise ValueError("Dataset cannot be empty")

    required = NUMERIC_COLUMNS + CATEGORICAL_COLUMNS + [TARGET_COLUMN]

    missing = set(required) - set(data.columns)

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    if data[required].isnull().all().any():
        raise ValueError("A required column contains only missing values")

    if not data[TARGET_COLUMN].dropna().isin([0, 1]).all():
        raise ValueError("Target must contain only 0 and 1")

    return True


def clean_outliers(train_data, test_data, factor=1.5):
    train_data = train_data.copy()
    test_data = test_data.copy()

    if factor <= 0:
        raise ValueError("Outlier factor must be positive")

    for column in NUMERIC_COLUMNS:
        lower = train_data[column].quantile(0.25)
        upper = train_data[column].quantile(0.75)

        iqr = upper - lower

        minimum = lower - factor * iqr
        maximum = upper + factor * iqr

        train_data[column] = train_data[column].clip(
            minimum, maximum
        )

        test_data[column] = test_data[column].clip(
            minimum, maximum
        )

    return train_data, test_data


def preprocess_data(data, test_size=0.2, random_state=42, factor=1.5):
    validate_data(data)

    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1")

    start_time = time.perf_counter()

    X = data[NUMERIC_COLUMNS + CATEGORICAL_COLUMNS].copy()
    y = data[TARGET_COLUMN].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y
    )

    X_train, X_test = clean_outliers(
        X_train,
        X_test,
        factor
    )

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    processor = ColumnTransformer([
        ("numeric", numeric_pipeline, NUMERIC_COLUMNS),
        ("categorical", categorical_pipeline, CATEGORICAL_COLUMNS)
    ])

    X_train_processed = processor.fit_transform(X_train)
    X_test_processed = processor.transform(X_test)

    feature_names = processor.get_feature_names_out()

    train_result = pd.DataFrame(
        X_train_processed,
        columns=feature_names
    )
    train_result[TARGET_COLUMN] = y_train.reset_index(drop=True)

    test_result = pd.DataFrame(
        X_test_processed,
        columns=feature_names
    )
    test_result[TARGET_COLUMN] = y_test.reset_index(drop=True)

    execution_time = time.perf_counter() - start_time

    return train_result, test_result, execution_time
