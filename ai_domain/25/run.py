from pathlib import Path
import json, time, sys
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shared"))
from generate_data import make_transactions

def summarize(df):
    required = {"date", "type", "category", "amount"}
    if not required.issubset(df.columns):
        raise ValueError("Missing required transaction columns")
    amounts = df["amount"].to_numpy(dtype=float)
    if not np.isfinite(amounts).all() or (amounts < 0).any():
        raise ValueError("Amounts must be finite and non-negative")
    kinds = df["type"].to_numpy()
    income = amounts[kinds == "income"]
    expense = amounts[kinds == "expense"]
    dates = pd.to_datetime(df["date"])
    months = dates.dt.to_period("M").astype(str).to_numpy()
    categories = df["category"].fillna("Unspecified").to_numpy()
    monthly = {}
    for month in np.unique(months):
        mask = months == month
        monthly[month] = {
            "income": round(float(amounts[mask & (kinds == "income")].sum()), 2),
            "expense": round(float(amounts[mask & (kinds == "expense")].sum()), 2)
        }
    category_expenses = {}
    for cat in np.unique(categories):
        category_expenses[str(cat)] = round(float(amounts[(categories == cat) & (kinds == "expense")].sum()), 2)
    return {
        "records": int(len(df)),
        "total_income": round(float(income.sum()), 2),
        "total_expenses": round(float(expense.sum()), 2),
        "net_cash_flow": round(float(income.sum() - expense.sum()), 2),
        "monthly": monthly,
        "expense_by_category": category_expenses
    }

def main():
    start = time.perf_counter()
    df = make_transactions(65000)
    result = summarize(df)
    elapsed = time.perf_counter() - start
    result["elapsed_seconds"] = round(elapsed, 4)
    out = Path("outputs"); out.mkdir(exist_ok=True)
    (out/"numpy_summary.json").write_text(json.dumps(result, indent=2))
    print(f"Processed {len(df):,} rows in {elapsed:.4f} seconds")
    print("Income:", result["total_income"])
    print("Expenses:", result["total_expenses"])
    print("Net cash flow:", result["net_cash_flow"])
    print("Saved outputs/numpy_summary.json")
if __name__ == "__main__":
    main()
