import time
import numpy as np
import pandas as pd
import matplotlib
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shared"))
from generate_data import make_transactions

def main():
    start = time.perf_counter()
    df = make_transactions(65000)
    elapsed = time.perf_counter() - start
    print("Environment check: OK")
    print("NumPy:", np.__version__)
    print("Pandas:", pd.__version__)
    print("Matplotlib:", matplotlib.__version__)
    print(f"Generated rows: {len(df):,}")
    print(f"Generation time: {elapsed:.4f} seconds")
    assert len(df) == 65000
if __name__ == "__main__":
    main()
