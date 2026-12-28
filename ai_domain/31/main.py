"""TF-IDF and linear SVM sentiment classification demo."""
from __future__ import annotations
import time
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

POSITIVE = [
    "excellent team and supportive manager",
    "great learning opportunities and friendly colleagues",
    "clear role and positive work environment",
    "helpful team with good career growth",
]
NEGATIVE = [
    "poor management and stressful work environment",
    "unclear role and no support from team",
    "limited growth and frustrating interview process",
    "bad communication and excessive workload",
]

def generate_reviews(n: int = 95_000, seed: int = 42) -> pd.DataFrame:
    if not isinstance(n, int) or n < 0:
        raise ValueError("n must be a non-negative integer")
    rng = np.random.default_rng(seed)
    texts, labels = [], []
    for _ in range(n):
        positive = bool(rng.integers(0, 2))
        phrase = POSITIVE[int(rng.integers(0, len(POSITIVE)))] if positive else NEGATIVE[int(rng.integers(0, len(NEGATIVE)))]
        prefix = "Review: " if rng.integers(0, 2) else "Employee feedback: "
        texts.append(prefix + phrase)
        labels.append("positive" if positive else "negative")
    return pd.DataFrame({"review_text": texts, "sentiment": labels})

def validate_reviews(df: pd.DataFrame) -> None:
    required = {"review_text", "sentiment"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    if df[list(required)].isnull().any().any():
        raise ValueError("Review text and sentiment cannot be missing")
    if not set(df["sentiment"].unique()).issubset({"positive", "negative"}):
        raise ValueError("Sentiment labels must be positive or negative")
    if (df["review_text"].astype(str).str.strip() == "").any():
        raise ValueError("Review text cannot be empty")

def train_classifier(df: pd.DataFrame, test_size: float = 0.2, seed: int = 42):
    validate_reviews(df)
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1")
    x_train, x_test, y_train, y_test = train_test_split(
        df["review_text"], df["sentiment"], test_size=test_size,
        random_state=seed, stratify=df["sentiment"]
    )
    model = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=5000)),
        ("svm", LinearSVC()),
    ])
    model.fit(x_train, y_train)
    predicted = model.predict(x_test)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, predicted, average="weighted", zero_division=0
    )
    metrics = {
        "accuracy": float(accuracy_score(y_test, predicted)),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
    }
    return model, x_test, y_test, predicted, metrics

def run(output_dir: str = "outputs", n: int = 95_000) -> dict:
    start = time.perf_counter()
    df = generate_reviews(n)
    model, x_test, y_test, predicted, metrics = train_classifier(df)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, out / "sentiment_svm.joblib")
    (out / "classification_report.txt").write_text(
        classification_report(y_test, predicted, zero_division=0), encoding="utf-8"
    )
    pd.DataFrame({"review_text": x_test, "actual": y_test, "predicted": predicted}).to_csv(
        out / "sentiment_predictions.csv", index=False
    )
    elapsed = time.perf_counter() - start
    result = {"records": len(df), **metrics, "elapsed_seconds": elapsed}
    pd.Series(result).to_json(out / "metrics.json", indent=2)
    return result

if __name__ == "__main__":
    for key, value in run().items():
        print(f"{key}: {value:,.4f}" if isinstance(value, float) else f"{key}: {value:,}")
