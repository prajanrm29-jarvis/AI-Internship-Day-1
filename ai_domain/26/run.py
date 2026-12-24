from pathlib import Path
import time, sys
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shared"))
from generate_data import make_transactions
from clean_data import clean_transactions

def main():
    start = time.perf_counter()
    raw = make_transactions(70000)
    df = clean_transactions(raw)
    out = Path("outputs"); out.mkdir(exist_ok=True)

    monthly = df.pivot_table(index="month", columns="type", values="amount",
                             aggfunc="sum", fill_value=0)
    monthly.to_csv(out/"monthly_summary.csv")
    monthly.plot(kind="line", marker="o", figsize=(10, 5))
    plt.title("Monthly income and expenses (synthetic data)")
    plt.xlabel("Month"); plt.ylabel("Amount (INR)")
    plt.tight_layout(); plt.savefig(out/"monthly_trend.png", dpi=150); plt.close()

    expense = df[df["type"] == "expense"].groupby("category")["amount"].sum().sort_values()
    expense.plot(kind="barh", figsize=(9, 5))
    plt.title("Expenses by category (synthetic data)")
    plt.xlabel("Total amount (INR)")
    plt.tight_layout(); plt.savefig(out/"category_expenses.png", dpi=150); plt.close()

    df["amount"].plot(kind="hist", bins=40, figsize=(9, 5))
    plt.title("Transaction amount distribution (synthetic data)")
    plt.xlabel("Amount (INR)")
    plt.tight_layout(); plt.savefig(out/"amount_distribution.png", dpi=150); plt.close()

    print(f"Visualized {len(df):,} cleaned records in {time.perf_counter()-start:.3f} seconds")
    print("Charts saved in outputs/")
if __name__ == "__main__":
    main()
