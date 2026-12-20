"""One-command execution for both Day 22 tasks."""
from attendance_preprocessing import run_pipeline
from attendance_visualization import run_visualization

if __name__ == "__main__":
    clean, summary, prep_time = run_pipeline()
    viz_result = run_visualization()
    print("\\nDAY 22 COMPLETE")
    print("Preprocessing:", summary)
    print(f"Preprocessing time: {prep_time:.4f} seconds")
    print("Visualization:", viz_result)
