import json, time
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent

def load_config():
    with open(ROOT/"config.json", encoding="utf-8") as f:
        cfg = json.load(f)
    if not isinstance(cfg.get("record_count"), int) or cfg["record_count"] < 20:
        raise ValueError("record_count must be an integer >= 20")
    return cfg

def create_sample_data(n=10000, seed=42):
    if not isinstance(n, int) or n < 20:
        raise ValueError("n must be an integer >= 20")
    rng = np.random.default_rng(seed)
    category = rng.choice(["Clothing","Footwear","Accessories","Home"], n)
    price = rng.normal(1200,450,n).clip(80)
    views = rng.integers(10,20000,n)
    rating = rng.uniform(2.5,5,n)
    discount = rng.uniform(0,60,n)
    sales = (views*(0.015+rating/500)*(1-discount/150)+rng.normal(0,15,n)).clip(0)
    return pd.DataFrame({
        "product_id":np.arange(1,n+1), "category":category,
        "price":price.round(2), "views":views, "rating":rating.round(2),
        "discount_pct":discount.round(1), "estimated_sales":sales.round(2)
    })

def validate_data(df):
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame")
    required = {"product_id","category","price","views","rating","discount_pct","estimated_sales"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    if df.empty:
        raise ValueError("Dataset cannot be empty")
    numeric = ["price","views","rating","discount_pct","estimated_sales"]
    if not np.isfinite(df[numeric].to_numpy(dtype=float)).all():
        raise ValueError("Numeric columns must contain finite values")
    return True

def create_visualizations(df, output_dir):
    validate_data(df)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    numeric = ["price","views","rating","discount_pct","estimated_sales"]
    corr = df[numeric].corr()
    fig, ax = plt.subplots(figsize=(8,6))
    im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(numeric)), numeric, rotation=35, ha="right")
    ax.set_yticks(range(len(numeric)), numeric)
    for i in range(len(numeric)):
        for j in range(len(numeric)):
            ax.text(j, i, f"{corr.iloc[i,j]:.2f}", ha="center", va="center", fontsize=8)
    ax.set_title("Product Feature Correlation Heatmap")
    fig.colorbar(im, ax=ax, label="Correlation")
    fig.tight_layout()
    fig.savefig(out/"correlation_heatmap.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8,5))
    for name, group in df.groupby("category"):
        ax.hist(group["price"], bins=35, alpha=0.4, density=True, label=name)
    ax.set(title="Price Distribution by Category", xlabel="Price", ylabel="Density")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out/"price_distribution.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8,5))
    ax.scatter(df["price"], df["estimated_sales"], alpha=0.25, s=10)
    ax.set(title="Price vs Estimated Sales", xlabel="Price", ylabel="Estimated sales")
    fig.tight_layout()
    fig.savefig(out/"price_vs_sales.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8,5))
    df.groupby("category")["estimated_sales"].mean().sort_values().plot(kind="bar", ax=ax)
    ax.set(title="Average Estimated Sales by Category", xlabel="Category", ylabel="Average estimated sales")
    fig.tight_layout()
    fig.savefig(out/"category_sales.png", dpi=150)
    plt.close(fig)
    corr.to_csv(out/"correlation_matrix.csv")
    return ["correlation_heatmap.png","price_distribution.png","price_vs_sales.png","category_sales.png"]

def main():
    cfg = load_config()
    data_path = ROOT/cfg["input_file"]
    output = ROOT/cfg["output_dir"]
    output.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    if data_path.exists():
        df = pd.read_csv(data_path)
    else:
        df = create_sample_data(cfg["record_count"], cfg["random_seed"])
        data_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(data_path, index=False)
    files = create_visualizations(df, output)
    elapsed = time.perf_counter()-start
    metrics = {"records":len(df), "charts_created":len(files),
               "runtime_seconds":round(elapsed,4), "chart_files":files}
    (output/"run_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Created {len(files)} charts from {len(df):,} records in {elapsed:.4f} seconds")
    print(f"Outputs: {output}")

if __name__ == "__main__":
    main()
