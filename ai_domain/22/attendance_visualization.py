"""Exploratory visualizations for the Student Attendance Portal."""
from pathlib import Path
import json
import time
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

REQUIRED_COLUMNS = {"student_id", "course", "section", "attendance_pct",
                    "classes_held", "assignments_completed", "semester"}

def create_visualizations(data, output_dir="outputs/charts"):
    if not isinstance(data, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame")
    missing = REQUIRED_COLUMNS - set(data.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    if data.empty:
        raise ValueError("Input dataset is empty")
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    sns.set_theme(style="whitegrid")

    plt.figure(figsize=(9, 5))
    sns.histplot(data=data, x="attendance_pct", bins=25, kde=True)
    plt.title("Student Attendance Percentage Distribution")
    plt.xlabel("Attendance (%)")
    plt.tight_layout()
    plt.savefig(out / "attendance_distribution.png", dpi=150)
    plt.close()

    plt.figure(figsize=(10, 5))
    course_order = data.groupby("course")["attendance_pct"].mean().sort_values().index
    sns.barplot(data=data, x="course", y="attendance_pct", order=course_order,
                errorbar=None)
    plt.title("Average Attendance by Course")
    plt.ylabel("Average attendance (%)")
    plt.xticks(rotation=25)
    plt.tight_layout()
    plt.savefig(out / "course_attendance.png", dpi=150)
    plt.close()

    numeric = data[["classes_held", "attendance_pct", "assignments_completed", "semester"]]
    plt.figure(figsize=(8, 6))
    sns.heatmap(numeric.corr(), annot=True, cmap="coolwarm", fmt=".2f", vmin=-1, vmax=1)
    plt.title("Attendance Features Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(out / "feature_correlation_heatmap.png", dpi=150)
    plt.close()

    plt.figure(figsize=(10, 5))
    sns.boxplot(data=data, x="course", y="attendance_pct")
    plt.title("Attendance Spread by Course")
    plt.xticks(rotation=25)
    plt.tight_layout()
    plt.savefig(out / "attendance_by_course_boxplot.png", dpi=150)
    plt.close()

    elapsed = time.perf_counter() - start
    return {"rows_visualized": int(len(data)), "charts_created": 4,
            "elapsed_seconds": round(elapsed, 4)}

def run_visualization(config_path="config.json"):
    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)
    clean_path = Path(config["output_dir"]) / "attendance_clean.csv"
    if clean_path.exists():
        data = pd.read_csv(clean_path)
    else:
        from attendance_preprocessing import load_data, preprocess_data
        data, _ = preprocess_data(load_data(config["input_path"]))
    result = create_visualizations(data, config["charts_dir"])
    out = Path(config["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([result]).to_csv(out / "visualization_timing.csv", index=False)
    return result

if __name__ == "__main__":
    print(run_visualization())
