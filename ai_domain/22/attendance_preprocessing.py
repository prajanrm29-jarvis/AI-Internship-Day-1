"""Preprocess synthetic student attendance data for the Student Attendance Portal."""
from pathlib import Path
import json
import time
import pandas as pd
from sklearn.model_selection import train_test_split

REQUIRED_COLUMNS = {
    "student_id", "course", "section", "classes_held",
    "attendance_pct", "assignments_completed", "semester"
}

def load_config(path="config.json"):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def load_data(path):
    frame = pd.read_csv(path)
    missing = REQUIRED_COLUMNS - set(frame.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    if frame.empty:
        raise ValueError("Input dataset is empty")
    return frame

def preprocess_data(frame):
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame")
    missing = REQUIRED_COLUMNS - set(frame.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    if frame.empty:
        raise ValueError("Input dataset is empty")

    data = frame.copy()
    before = len(data)
    data = data.drop_duplicates(subset=["student_id"], keep="first")
    duplicate_count = before - len(data)

    data["course"] = data["course"].fillna("UNKNOWN").astype(str)
    data["section"] = data["section"].fillna("UNKNOWN").astype(str)
    numeric_cols = ["classes_held", "attendance_pct", "assignments_completed", "semester"]
    for col in numeric_cols:
        data[col] = pd.to_numeric(data[col], errors="coerce")
        data[col] = data[col].fillna(data[col].median())

    # Valid range checks and IQR-based clipping for attendance percentage.
    data["attendance_pct"] = data["attendance_pct"].clip(0, 100)
    q1, q3 = data["attendance_pct"].quantile([0.25, 0.75])
    iqr = q3 - q1
    lower, upper = max(0, q1 - 1.5 * iqr), min(100, q3 + 1.5 * iqr)
    data["attendance_pct"] = data["attendance_pct"].clip(lower, upper)
    data["classes_held"] = data["classes_held"].clip(lower=1)
    data["assignments_completed"] = data["assignments_completed"].clip(0, 10)
    data["semester"] = data["semester"].clip(1, 8).round().astype(int)

    data["attendance_eligible"] = (data["attendance_pct"] >= 75).astype(int)
    data["course_code"] = data["course"].astype("category").cat.codes
    data["section_code"] = data["section"].astype("category").cat.codes
    data = data.reset_index(drop=True)
    summary = {
        "raw_rows": int(before),
        "processed_rows": int(len(data)),
        "duplicates_removed": int(duplicate_count),
        "missing_values_after": int(data.isna().sum().sum())
    }
    return data, summary

def split_dataset(data, test_size=0.2, random_state=22):
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1")
    features = data[["classes_held", "attendance_pct", "assignments_completed",
                     "semester", "course_code", "section_code"]]
    target = data["attendance_eligible"]
    return train_test_split(features, target, test_size=test_size,
                            random_state=random_state, stratify=target)

def run_pipeline(config_path="config.json"):
    config = load_config(config_path)
    start = time.perf_counter()
    raw = load_data(config["input_path"])
    clean, summary = preprocess_data(raw)
    X_train, X_test, y_train, y_test = split_dataset(
        clean, config["test_size"], config["random_state"])
    out = Path(config["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    clean.to_csv(out / "attendance_clean.csv", index=False)
    pd.DataFrame({"Metric": list(summary), "Value": list(summary.values())}).to_csv(
        out / "preprocessing_summary.csv", index=False)
    pd.concat([X_train, y_train.rename("attendance_eligible")], axis=1).to_csv(
        out / "train.csv", index=False)
    pd.concat([X_test, y_test.rename("attendance_eligible")], axis=1).to_csv(
        out / "test.csv", index=False)
    elapsed = time.perf_counter() - start
    (out / "preprocessing_timing.txt").write_text(
        f"Rows processed: {len(raw):,}\\nElapsed seconds: {elapsed:.4f}\\n",
        encoding="utf-8")
    return clean, summary, elapsed

if __name__ == "__main__":
    clean, summary, elapsed = run_pipeline()
    print("Preprocessing complete:", summary)
    print(f"Elapsed time: {elapsed:.4f} seconds")
