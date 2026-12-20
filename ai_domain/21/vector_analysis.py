import json
import time
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

def calculate_attendance(classes_held, classes_attended, threshold=75.0):
    held = np.asarray(classes_held, dtype=np.float64)
    attended = np.asarray(classes_attended, dtype=np.float64)
    if held.ndim != 1 or attended.ndim != 1:
        raise ValueError("Inputs must be one-dimensional arrays")
    if held.shape != attended.shape:
        raise ValueError("Input arrays must have equal lengths")
    if not np.isfinite(held).all() or not np.isfinite(attended).all():
        raise ValueError("Inputs must contain finite numbers")
    if (held < 0).any() or (attended < 0).any():
        raise ValueError("Class counts cannot be negative")
    if (attended > held).any():
        raise ValueError("Attended classes cannot exceed classes held")
    if not 0 <= threshold <= 100:
        raise ValueError("Threshold must be between 0 and 100")
    percent = np.divide(attended * 100.0, held,
                        out=np.zeros_like(attended), where=held != 0)
    eligible = percent >= threshold
    return np.round(percent, 2), eligible

def run_vector_analysis():
    with (ROOT / "config.json").open(encoding="utf-8") as f:
        cfg = json.load(f)
    df = pd.read_csv(ROOT / cfg["dataset_path"])
    held = df["classes_held"].to_numpy()
    attended = df["classes_attended"].to_numpy()

    timings = []
    for _ in range(cfg["benchmark_repeats"]):
        start = time.perf_counter()
        percentages, eligible = calculate_attendance(
            held, attended, cfg["attendance_eligibility_percent"]
        )
        timings.append(time.perf_counter() - start)

    df["attendance_percent"] = percentages
    df["eligible"] = eligible
    out = ROOT / cfg["output_dir"]
    out.mkdir(parents=True, exist_ok=True)
    df.groupby("course", as_index=False).agg(
        record_count=("student_id", "count"),
        mean_attendance=("attendance_percent", "mean"),
        eligible_count=("eligible", "sum")
    ).round(2).to_csv(out / "task2_vector_summary.csv", index=False)

    report = {
        "records_processed": int(len(df)),
        "eligible_records": int(eligible.sum()),
        "ineligible_records": int((~eligible).sum()),
        "mean_attendance_percent": round(float(percentages.mean()), 2),
        "best_vectorized_runtime_seconds": round(min(timings), 6),
        "mean_vectorized_runtime_seconds": round(float(np.mean(timings)), 6)
    }
    pd.DataFrame([report]).to_csv(out / "task2_metrics.csv", index=False)
    return report

if __name__ == "__main__":
    print(run_vector_analysis())
