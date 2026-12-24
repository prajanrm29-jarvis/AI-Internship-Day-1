import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier


POSITIVE = [
    "cashback received", "salary credited", "refund processed",
    "reward points earned", "discount applied", "interest received",
    "payment received", "bonus credited"
]
NEGATIVE = [
    "late fee charged", "unexpected charge", "payment declined",
    "subscription renewal charged", "penalty deducted", "overdraft fee",
    "extra service fee", "high transaction charge"
]
NEUTRAL = [
    "monthly rent payment", "grocery purchase", "electricity bill paid",
    "mobile recharge", "bus ticket purchase", "water bill payment",
    "fuel purchase", "internet bill payment"
]


def generate_sentiment_data(n_records=75000, random_state=42):
    if not isinstance(n_records, int) or n_records < 30:
        raise ValueError("n_records must be an integer of at least 30")
    rng = np.random.default_rng(random_state)
    templates = {"positive": POSITIVE, "negative": NEGATIVE, "neutral": NEUTRAL}
    labels = np.array(list(templates.keys()))
    selected = rng.choice(labels, size=n_records, replace=True)
    descriptions = [
        f"{rng.choice(templates[label])} reference {int(rng.integers(10000, 99999))}"
        for label in selected
    ]
    return pd.DataFrame({"description": descriptions, "sentiment": selected})


def build_model(model_name="svm", random_state=42):
    if model_name == "svm":
        classifier = LinearSVC(random_state=random_state)
    elif model_name == "decision_tree":
        classifier = DecisionTreeClassifier(max_depth=30, random_state=random_state)
    else:
        raise ValueError("model_name must be 'svm' or 'decision_tree'")
    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=10000)),
        ("classifier", classifier)
    ])


def train_and_evaluate(df, model_name="svm", test_size=0.2, random_state=42):
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame")
    if not {"description", "sentiment"}.issubset(df.columns):
        raise ValueError("Dataset must contain description and sentiment columns")
    if df.empty or df[["description", "sentiment"]].isna().any().any():
        raise ValueError("Dataset must be non-empty and contain no missing values")
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1")
    if df["sentiment"].nunique() < 2:
        raise ValueError("At least two sentiment classes are required")

    X_train, X_test, y_train, y_test = train_test_split(
        df["description"].astype(str), df["sentiment"].astype(str),
        test_size=test_size, random_state=random_state, stratify=df["sentiment"]
    )
    model = build_model(model_name, random_state)
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    metrics = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "test_rows": int(len(y_test)),
        "confusion_matrix": confusion_matrix(
            y_test, predictions, labels=["negative", "neutral", "positive"]
        ).tolist(),
        "classification_report": classification_report(
            y_test, predictions, output_dict=True, zero_division=0
        )
    }
    return model, metrics, y_test.reset_index(drop=True), pd.Series(predictions)


def run(config_path="config.json"):
    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    start = time.perf_counter()
    df = generate_sentiment_data(config["n_records"], config["random_state"])
    data_seconds = time.perf_counter() - start

    start = time.perf_counter()
    model, metrics, actual, predicted = train_and_evaluate(
        df, config["model"], config["test_size"], config["random_state"]
    )
    training_seconds = time.perf_counter() - start

    metrics["records"] = len(df)
    metrics["data_generation_seconds"] = round(data_seconds, 4)
    metrics["training_evaluation_seconds"] = round(training_seconds, 4)
    pd.DataFrame({"description": df.loc[actual.index, "description"].reset_index(drop=True),
                  "actual_sentiment": actual,
                  "predicted_sentiment": predicted}).to_csv(
        output_dir / "predictions.csv", index=False
    )
    df.head(1000).to_csv(output_dir / "sample_sentiment_data.csv", index=False)
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


if __name__ == "__main__":
    summary = run()
    print(json.dumps({k: v for k, v in summary.items() if k != "classification_report"}, indent=2))
