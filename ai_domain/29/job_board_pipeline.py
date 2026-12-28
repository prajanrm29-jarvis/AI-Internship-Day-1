"""Small, testable data pipeline for synthetic job-board records."""
from __future__ import annotations
import time
import pandas as pd

REQUIRED_COLUMNS = {"job_id", "title", "company", "location", "salary_min", "salary_max"}

def build_sample_data(record_count: int = 85_000) -> pd.DataFrame:
    if not isinstance(record_count, int) or record_count < 0:
        raise ValueError("record_count must be a non-negative integer")
    titles = ["Python Developer", "Data Analyst", "Java Developer", "QA Engineer"]
    companies = ["Northstar Labs", "BluePeak", "Cedar Systems", "Orbit Tech"]
    locations = ["Chennai", "Bengaluru", "Hyderabad", "Remote"]
    rows = {
        "job_id": range(1, record_count + 1),
        "title": [titles[i % len(titles)] for i in range(record_count)],
        "company": [companies[i % len(companies)] for i in range(record_count)],
        "location": [locations[i % len(locations)] for i in range(record_count)],
        "salary_min": [300000 + (i % 8) * 50000 for i in range(record_count)],
        "salary_max": [500000 + (i % 8) * 50000 for i in range(record_count)],
    }
    return pd.DataFrame(rows)

def validate_jobs(df: pd.DataFrame) -> None:
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    if df[list(REQUIRED_COLUMNS)].isnull().any().any():
        raise ValueError("Required job fields cannot contain missing values")
    if (df["salary_min"] < 0).any() or (df["salary_max"] < df["salary_min"]).any():
        raise ValueError("Salary values are invalid")

def clean_jobs(df: pd.DataFrame) -> pd.DataFrame:
    validate_jobs(df)
    cleaned = df.drop_duplicates(subset="job_id").copy()
    for col in ("title", "company", "location"):
        cleaned[col] = cleaned[col].astype(str).str.strip()
    return cleaned.reset_index(drop=True)

def run_pipeline(record_count: int = 85_000) -> tuple[pd.DataFrame, float]:
    start = time.perf_counter()
    raw = build_sample_data(record_count)
    result = clean_jobs(raw)
    elapsed = time.perf_counter() - start
    return result, elapsed

if __name__ == "__main__":
    jobs, seconds = run_pipeline()
    print(f"Processed {len(jobs):,} job records in {seconds:.3f} seconds")
    print(jobs.head())
