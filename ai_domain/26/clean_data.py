import pandas as pd
def clean_transactions(df):
    data = df.copy()
    data["date"] = pd.to_datetime(data["date"], errors="coerce")
    data["amount"] = pd.to_numeric(data["amount"], errors="coerce")
    data["type"] = data["type"].astype("string").str.lower().str.strip()
    data["category"] = data["category"].fillna("Unspecified").astype("string").str.strip()
    data = data.drop_duplicates(subset=["transaction_id"])
    data = data.dropna(subset=["date", "amount"])
    data = data[(data["amount"] >= 0) & data["type"].isin(["income", "expense"])]
    data["month"] = data["date"].dt.to_period("M").astype(str)
    return data.reset_index(drop=True)
