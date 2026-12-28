"""Vectorized analytics for synthetic job-board records."""
from __future__ import annotations
import time
import numpy as np

def create_job_arrays(n: int = 85_000) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not isinstance(n, int) or n < 0:
        raise ValueError("n must be a non-negative integer")
    salary_min = 300_000 + (np.arange(n) % 8) * 50_000
    salary_max = salary_min + 200_000
    # Three illustrative skill indicators per job: Python, SQL, communication.
    skills = np.column_stack((
        (np.arange(n) % 2 == 0),
        (np.arange(n) % 3 == 0),
        (np.arange(n) % 5 == 0),
    )).astype(float)
    return salary_min.astype(float), salary_max.astype(float), skills

def analyze_jobs(n: int = 85_000) -> dict:
    start = time.perf_counter()
    low, high, skills = create_job_arrays(n)
    salary_midpoint = (low + high) / 2
    salary_range = high - low
    candidate_profile = np.array([1.0, 1.0, 0.5])
    match_score = skills @ candidate_profile
    elapsed = time.perf_counter() - start
    return {
        "record_count": int(n),
        "average_salary_midpoint": float(np.mean(salary_midpoint)) if n else 0.0,
        "average_salary_range": float(np.mean(salary_range)) if n else 0.0,
        "average_skill_match_score": float(np.mean(match_score)) if n else 0.0,
        "elapsed_seconds": elapsed,
    }

if __name__ == "__main__":
    result = analyze_jobs()
    for key, value in result.items():
        print(f"{key}: {value:,.4f}" if isinstance(value, float) else f"{key}: {value:,}")
