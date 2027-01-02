import time
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, classification_report
from config import NUM_RECORDS, RANDOM_STATE, TEST_SIZE

POSITIVE = [
    "The event was amazing and well organized",
    "I loved the music and the friendly staff",
    "Booking was easy and the experience was great",
    "Excellent venue and a wonderful evening",
    "The ticket process was smooth and fast"
]
NEGATIVE = [
    "The event was disappointing and poorly organized",
    "I disliked the long queue and rude staff",
    "Booking was confusing and the experience was bad",
    "Terrible venue and an unpleasant evening",
    "The ticket process was slow and frustrating"
]

def make_data(n):
    texts, labels = [], []
    for i in range(n):
        label = i % 2
        base = POSITIVE if label == 1 else NEGATIVE
        texts.append(base[(i // 2) % len(base)])
        labels.append(label)
    return np.array(texts), np.array(labels)

def main():
    start = time.perf_counter()
    X, y = make_data(NUM_RECORDS)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    model = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2))),
        ("svm", LinearSVC())
    ])
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    print(f"Records: {len(X):,}")
    print(f"Accuracy: {accuracy_score(y_test, predictions):.4f}")
    print(classification_report(y_test, predictions, target_names=["negative", "positive"], zero_division=0))
    print(f"Elapsed time: {time.perf_counter() - start:.2f} seconds")
if __name__ == "__main__":
    main()
