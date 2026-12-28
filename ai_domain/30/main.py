"""Exploratory charts for synthetic job-board records."""
from __future__ import annotations
import time
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def generate_jobs(n: int = 90_000, seed: int = 42) -> pd.DataFrame:
    if not isinstance(n, int) or n < 0:
        raise ValueError("n must be a non-negative integer")
    rng = np.random.default_rng(seed)
    titles = np.array(["Python Developer", "Data Analyst", "Java Developer", "QA Engineer"])
    locations = np.array(["Chennai", "Bengaluru", "Hyderabad", "Remote"])
    salary = rng.integers(350_000, 1_800_001, size=n)
    return pd.DataFrame({
        "title": rng.choice(titles, size=n),
        "location": rng.choice(locations, size=n),
        "salary": salary,
        "experience_years": rng.integers(0, 16, size=n),
    })

def create_visualizations(df: pd.DataFrame, output_dir: str = "outputs") -> list[str]:
    required = {"title", "location", "salary", "experience_years"}
    if required - set(df.columns):
        raise ValueError(f"Missing columns: {sorted(required - set(df.columns))}")
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    created = []

    fig, ax = plt.subplots()
    df["location"].value_counts().sort_index().plot(kind="bar", ax=ax)
    ax.set_title("Job postings by location")
    ax.set_xlabel("Location")
    ax.set_ylabel("Number of postings")
    fig.tight_layout()
    path = out / "jobs_by_location.png"
    fig.savefig(path, dpi=140)
    plt.close(fig)
    created.append(str(path))

    fig, ax = plt.subplots()
    ax.hist(df["salary"], bins=30)
    ax.set_title("Salary distribution")
    ax.set_xlabel("Annual salary (INR)")
    ax.set_ylabel("Frequency")
    fig.tight_layout()
    path = out / "salary_distribution.png"
    fig.savefig(path, dpi=140)
    plt.close(fig)
    created.append(str(path))

    fig, ax = plt.subplots()
    df.groupby("title")["salary"].mean().sort_values().plot(kind="bar", ax=ax)
    ax.set_title("Average salary by job title")
    ax.set_xlabel("Job title")
    ax.set_ylabel("Average annual salary (INR)")
    fig.tight_layout()
    path = out / "average_salary_by_title.png"
    fig.savefig(path, dpi=140)
    plt.close(fig)
    created.append(str(path))

    numeric = df[["salary", "experience_years"]].corr()
    fig, ax = plt.subplots()
    image = ax.imshow(numeric, aspect="auto")
    ax.set_xticks(range(len(numeric.columns)), numeric.columns, rotation=20)
    ax.set_yticks(range(len(numeric.index)), numeric.index)
    ax.set_title("Numeric feature correlation heatmap")
    for i in range(len(numeric.index)):
        for j in range(len(numeric.columns)):
            ax.text(j, i, f"{numeric.iloc[i, j]:.2f}", ha="center", va="center")
    fig.colorbar(image, ax=ax)
    fig.tight_layout()
    path = out / "correlation_heatmap.png"
    fig.savefig(path, dpi=140)
    plt.close(fig)
    created.append(str(path))
    return created

def run(output_dir: str = "outputs", n: int = 90_000) -> dict:
    start = time.perf_counter()
    df = generate_jobs(n)
    charts = create_visualizations(df, output_dir)
    elapsed = time.perf_counter() - start
    return {"records": len(df), "charts_created": len(charts),
            "average_salary": float(df["salary"].mean()) if len(df) else 0.0,
            "elapsed_seconds": elapsed, "files": charts}

if __name__ == "__main__":
    result = run()
    for key, value in result.items():
        print(f"{key}: {value}")
