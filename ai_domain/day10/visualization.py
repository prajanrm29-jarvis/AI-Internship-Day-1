
import os
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns


REQUIRED_COLUMNS = [
    "age",
    "wait_days",
    "appointment_duration",
    "department",
    "appointment_type"
]


def validate_data(data):
    if not isinstance(data, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame")

    if data.empty:
        raise ValueError("Dataset cannot be empty")

    missing = set(REQUIRED_COLUMNS) - set(data.columns)

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    for column in REQUIRED_COLUMNS[:3]:
        if not pd.api.types.is_numeric_dtype(data[column]):
            raise TypeError(f"{column} must be numeric")

        values = data[column].dropna().to_numpy()

        if not np.isfinite(values).all():
            raise ValueError(f"{column} contains invalid values")

        if (values < 0).any():
            raise ValueError(f"{column} cannot contain negative values")

        if data[column].notna().sum() == 0:
            raise ValueError(f"{column} contains only missing values")

    for column in REQUIRED_COLUMNS[3:]:
        if data[column].notna().sum() == 0:
            raise ValueError(f"{column} contains only missing values")

    return True


def create_correlation_plot(data, output_dir):
    validate_data(data)
    os.makedirs(output_dir, exist_ok=True)

    numeric_data = data[
        ["age", "wait_days", "appointment_duration"]
    ]

    correlation = numeric_data.corr()

    plt.figure(figsize=(8, 6))

    sns.heatmap(
        correlation,
        annot=True,
        cmap="coolwarm",
        fmt=".2f",
        vmin=-1,
        vmax=1
    )

    plt.title("Appointment Feature Correlation Heatmap")
    plt.tight_layout()

    path = os.path.join(
        output_dir,
        "correlation_heatmap.png"
    )

    plt.savefig(path, dpi=150)
    plt.close()

    return correlation


def create_distribution_plots(data, output_dir):
    validate_data(data)
    os.makedirs(output_dir, exist_ok=True)

    features = [
        "age",
        "wait_days",
        "appointment_duration"
    ]

    for feature in features:
        values = data[feature].dropna()

        if len(values) < 2:
            raise ValueError(
                f"At least two valid values required for {feature}"
            )

        plt.figure(figsize=(8, 5))

        sns.histplot(
            values,
            kde=True,
            stat="density"
        )

        plt.title(f"Distribution of {feature}")
        plt.xlabel(feature)
        plt.ylabel("Density")
        plt.tight_layout()

        path = os.path.join(
            output_dir,
            f"{feature}_distribution.png"
        )

        plt.savefig(path, dpi=150)
        plt.close()


def create_department_plot(data, output_dir):
    validate_data(data)
    os.makedirs(output_dir, exist_ok=True)

    plt.figure(figsize=(8, 5))

    sns.countplot(
        data=data,
        x="department",
        order=data["department"].value_counts().index
    )

    plt.title("Appointments by Department")
    plt.xlabel("Department")
    plt.ylabel("Appointment Count")
    plt.xticks(rotation=20)
    plt.tight_layout()

    path = os.path.join(
        output_dir,
        "department_counts.png"
    )

    plt.savefig(path, dpi=150)
    plt.close()
