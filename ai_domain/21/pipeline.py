import json
import time
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

def load_config():
    with (ROOT / "config.json").open(encoding="utf-8") as f:
        return json.load(f)

def validate_attendance(df):
    required = {"student_id", "course", "classes_held", "classes_attended"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    if df.empty:
        raise ValueError("Attendance dataset is empty")
    if df[list(required)].isnull().any().any():
        raise ValueError("Required fields contain missing values")
    if (df["classes_held"] < 0).any() or (df["classes_attended"] < 0).any():
        raise ValueError("Class counts cannot be negative")
    if (df["classes_attended"] > df["classes_held"]).any():
        raise ValueError("Attended classes cannot exceed classes held")
    if not df["student_id"].astype(str).str.len().gt(0).all():
        raise ValueError("Student ID cannot be blank")
    return True

def make_synthetic_data(target_rows=45000, seed=21):
    import numpy as np
    rng = np.random.default_rng(seed)
    courses = np.array(["Mathematics", "Programming", "Physics", "English", "Data Science"])
    held = rng.integers(20, 61, size=target_rows)
    attended = np.array([rng.integers(0, h + 1) for h in held])
    return pd.DataFrame({
        "student_id": [f"STU{i:06d}" for i in range(target_rows)],
        "course": rng.choice(courses, size=target_rows),
        "classes_held": held,
        "classes_attended": attended
    })

def run_pipeline():
    cfg = load_config()
    data_path = ROOT / cfg["dataset_path"]
    output_dir = ROOT / cfg["output_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)

    start = time.perf_counter()
    if data_path.exists():
        df = pd.read_csv(data_path)
    else:
        df = make_synthetic_data(cfg["record_target"], cfg["random_seed"])
        data_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(data_path, index=False)

    validate_attendance(df)
    df["attendance_percent"] = (
        100.0 * df["classes_attended"] / df["classes_held"].replace(0, pd.NA)
    ).fillna(0).round(2)
    df["eligible"] = df["attendance_percent"] >= cfg["attendance_eligibility_percent"]
    summary = df.groupby("course", as_index=False).agg(
        student_records=("student_id", "count"),
        average_attendance=("attendance_percent", "mean"),
        eligible_records=("eligible", "sum")
    )
    summary["average_attendance"] = summary["average_attendance"].round(2)
    summary.to_csv(output_dir / "task1_course_summary.csv", index=False)
    elapsed = time.perf_counter() - start
    (output_dir / "task1_timing.txt").write_text(
        f"Rows processed: {len(df)}\nElapsed seconds: {elapsed:.6f}\n",
        encoding="utf-8"
    )
    return {"rows": len(df), "elapsed_seconds": round(elapsed, 6)}

if __name__ == "__main__":
    print(run_pipeline())
