import json, time
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from data_generator import make_food_delivery_data

def validate_frame(df):
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame")
    if df.empty:
        raise ValueError("Input dataset is empty")
    required = {"distance_km","prep_time_min","delivery_time_min","order_value_inr","customer_rating","city","traffic_level"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

def create_visualizations(df, output_dir="outputs", dpi=120):
    validate_frame(df)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    numeric = ["distance_km","prep_time_min","delivery_time_min","order_value_inr","customer_rating"]
    start = time.perf_counter()
    corr = df[numeric].corr(numeric_only=True)
    plt.figure(figsize=(8,6))
    sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f", square=True)
    plt.title("Food Delivery Tracker – Feature Correlations")
    plt.tight_layout()
    plt.savefig(out/"correlation_heatmap.png", dpi=dpi)
    plt.close()

    fig, axes = plt.subplots(2,2,figsize=(12,8))
    for ax, col in zip(axes.flat, ["delivery_time_min","distance_km","prep_time_min","order_value_inr"]):
        sns.histplot(df[col].dropna(), kde=True, ax=ax)
        ax.set_title(f"Distribution of {col.replace('_',' ').title()}")
    fig.tight_layout()
    fig.savefig(out/"distribution_curves.png", dpi=dpi)
    plt.close(fig)

    plt.figure(figsize=(9,5))
    sns.boxplot(data=df, x="traffic_level", y="delivery_time_min", order=["Low","Medium","High"])
    plt.title("Delivery Time by Traffic Level")
    plt.tight_layout()
    plt.savefig(out/"traffic_delivery_comparison.png", dpi=dpi)
    plt.close()

    plt.figure(figsize=(9,5))
    sns.scatterplot(data=df.sample(min(3000,len(df)), random_state=42),
                    x="distance_km", y="delivery_time_min", hue="traffic_level", alpha=.55)
    plt.title("Distance vs Delivery Time (sample of up to 3,000 orders)")
    plt.tight_layout()
    plt.savefig(out/"distance_vs_delivery.png", dpi=dpi)
    plt.close()

    corr.to_csv(out/"correlation_matrix.csv")
    elapsed = time.perf_counter()-start
    summary = {"records":len(df),"charts_created":4,"runtime_seconds":round(elapsed,3),
               "missing_values":int(df.isna().sum().sum())}
    (out/"visualization_metrics.json").write_text(json.dumps(summary, indent=2))
    return corr, summary

def main():
    cfg = json.loads(Path("config.json").read_text())
    df = make_food_delivery_data(cfg["n_records"], cfg["random_state"])
    corr, summary = create_visualizations(df, dpi=cfg["figure_dpi"])
    print(json.dumps(summary, indent=2))
    print(corr.round(2))
if __name__ == "__main__":
    main()
