import json
import time
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC


BASE_DIR = Path(__file__).resolve().parent


def load_config(path=BASE_DIR / "config.json"):
    with open(path, "r", encoding="utf-8") as file:
        config = json.load(file)
    required = {"test_size", "random_state", "max_features"}
    if not required.issubset(config):
        raise ValueError("Configuration is missing required settings.")
    if not 0 < config["test_size"] < 1:
        raise ValueError("test_size must be between 0 and 1.")
    if config["max_features"] <= 0:
        raise ValueError("max_features must be positive.")
    return config


def validate_feedback_data(data):
    required = {"feedback", "sentiment"}
    if not isinstance(data, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")
    if not required.issubset(data.columns):
        raise ValueError("Data must contain feedback and sentiment columns.")
    if data.empty:
        raise ValueError("Dataset cannot be empty.")
    if data[list(required)].isnull().any().any():
        raise ValueError("Feedback and sentiment cannot contain missing values.")

    feedback = data["feedback"].astype(str).str.strip()
    if (feedback == "").any():
        raise ValueError("Feedback cannot be blank.")

    allowed = {"positive", "negative", "neutral"}
    labels = set(data["sentiment"].astype(str).str.lower().unique())
    if not labels.issubset(allowed):
        raise ValueError("Sentiment labels must be positive, negative, or neutral.")
    if len(labels) < 2:
        raise ValueError("At least two sentiment classes are required.")
    return data.copy()


def create_sample_data():
    rows = [
        ("The doctor was kind and explained everything clearly.", "positive"),
        ("Booking was quick and the staff were helpful.", "positive"),
        ("The appointment started on time and went smoothly.", "positive"),
        ("The hospital was clean and the process was easy.", "positive"),
        ("The nurse was polite and guided me well.", "positive"),
        ("I received a useful reminder before my appointment.", "positive"),
        ("The doctor listened carefully to my concerns.", "positive"),
        ("The online booking process was simple.", "positive"),
        ("The staff were rude and did not help me.", "negative"),
        ("My appointment was delayed for a very long time.", "negative"),
        ("The booking website kept showing an error.", "negative"),
        ("Nobody informed me that the doctor was unavailable.", "negative"),
        ("I had to repeat my details several times.", "negative"),
        ("The waiting area was overcrowded and uncomfortable.", "negative"),
        ("The appointment was cancelled without notice.", "negative"),
        ("The phone line was busy and nobody called back.", "negative"),
        ("I booked an appointment for next Monday.", "neutral"),
        ("The appointment is scheduled for 10 AM.", "neutral"),
        ("I visited the cardiology department today.", "neutral"),
        ("My booking reference is A1025.", "neutral"),
        ("The consultation lasted about fifteen minutes.", "neutral"),
        ("I changed my appointment to the afternoon.", "neutral"),
        ("The hospital sent a confirmation message.", "neutral"),
        ("My appointment was with the general physician.", "neutral"),
    ]
    return pd.DataFrame(rows, columns=["feedback", "sentiment"])


def build_model(max_features=1000):
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            ngram_range=(1, 2),
            max_features=max_features
        )),
        ("classifier", LinearSVC())
    ])


def train_and_evaluate(data=None, config=None):
    config = config or load_config()
    data = create_sample_data() if data is None else data
    data = validate_feedback_data(data)

    start = time.perf_counter()
    x_train, x_test, y_train, y_test = train_test_split(
        data["feedback"],
        data["sentiment"],
        test_size=config["test_size"],
        random_state=config["random_state"],
        stratify=data["sentiment"]
    )

    model = build_model(config["max_features"])
    model.fit(x_train, y_train)
    predictions = model.predict(x_test)
    elapsed = time.perf_counter() - start

    metrics = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "elapsed_seconds": round(elapsed, 4),
        "report": classification_report(
            y_test, predictions, zero_division=0
        )
    }
    return model, metrics


def predict_sentiment(model, feedback):
    if not isinstance(feedback, str):
        raise TypeError("Feedback must be a string.")
    if not feedback.strip():
        raise ValueError("Feedback cannot be blank.")
    return str(model.predict([feedback.strip()])[0])


if __name__ == "__main__":
    config = load_config()
    model, metrics = train_and_evaluate(config=config)

    print("Hospital Appointment Feedback Sentiment Classifier")
    print(f"Accuracy: {metrics['accuracy']:.2%}")
    print(f"Training + evaluation time: {metrics['elapsed_seconds']} seconds")
    print(metrics["report"])

    examples = [
        "The staff were helpful and the doctor was kind.",
        "My appointment was delayed and nobody informed me.",
        "My appointment is scheduled for Friday morning."
    ]
    for item in examples:
        print(f"{item} -> {predict_sentiment(model, item)}")
