"""Day 34 Task 2: exploratory visualizations for event ticket bookings."""
from pathlib import Path
import json
import time
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from task1_preprocessing import create_sample_data

ROOT = Path(__file__).resolve().parent
CONFIG = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
OUT_DIR = ROOT / CONFIG["output_dir"]


def make_visualizations(df, output_dir=OUT_DIR):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    data = df.copy()
    data["booking_value"] = data["ticket_price"] * data["tickets"]

    # 1. Booking count by event type
    plt.figure(figsize=(8, 5))
    sns.countplot(data=data, x="event_type", order=data["event_type"].value_counts().index)
    plt.title("Bookings by Event Type")
    plt.xlabel("Event type")
    plt.ylabel("Number of bookings")
    plt.tight_layout()
    plt.savefig(output_dir / "bookings_by_event.png", dpi=150)
    plt.close()

    # 2. Distribution of ticket prices
    plt.figure(figsize=(8, 5))
    sns.histplot(data=data, x="ticket_price", bins=35, kde=True)
    plt.title("Ticket Price Distribution")
    plt.xlabel("Ticket price (INR)")
    plt.tight_layout()
    plt.savefig(output_dir / "ticket_price_distribution.png", dpi=150)
    plt.close()

    # 3. Box plot to inspect spread and outliers
    plt.figure(figsize=(8, 5))
    sns.boxplot(data=data, x="event_type", y="ticket_price")
    plt.title("Ticket Price Spread by Event Type")
    plt.tight_layout()
    plt.savefig(output_dir / "ticket_price_boxplot.png", dpi=150)
    plt.close()

    # 4. Correlation heatmap for numeric features
    numeric = data[["ticket_price", "tickets", "days_before_event", "booking_value"]]
    plt.figure(figsize=(7, 5))
    sns.heatmap(numeric.corr(), annot=True, cmap="coolwarm", fmt=".2f")
    plt.title("Booking Feature Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(output_dir / "feature_correlation_heatmap.png", dpi=150)
    plt.close()

    # 5. Scatter plot: lead time versus booking value
    plt.figure(figsize=(8, 5))
    sample = data.sample(min(5000, len(data)), random_state=42)
    sns.scatterplot(data=sample, x="days_before_event", y="booking_value",
                    hue="event_type", alpha=0.55, s=18)
    plt.title("Booking Value vs Days Before Event (sample)")
    plt.tight_layout()
    plt.savefig(output_dir / "booking_value_scatter.png", dpi=150)
    plt.close()

    summary = data.groupby("event_type").agg(
        booking_count=("booking_id", "count"),
        average_ticket_price=("ticket_price", "mean"),
        average_booking_value=("booking_value", "mean")
    ).round(2)
    summary.to_csv(output_dir / "visualization_summary.csv")
    return summary


def main():
    start = time.perf_counter()
    input_path = ROOT / CONFIG["data_dir"] / "bookings.csv"
    if input_path.exists():
        df = pd.read_csv(input_path)
    else:
        df = create_sample_data(CONFIG["record_count"], CONFIG["random_seed"])
    summary = make_visualizations(df)
    elapsed = time.perf_counter() - start
    report = {"records_visualized": int(len(df)), "charts_saved": 5,
              "elapsed_seconds": round(elapsed, 4)}
    (OUT_DIR / "visualization_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(summary)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
