# Day 34 – Event Ticket Booking

Two tasks:
1. **Pandas Data Pre-processing** – clean, encode, and split event ticket booking data.
2. **Exploratory Data Visualizations** – create charts, correlations, a feature heatmap, and distribution plots.

## Setup
```bash
python -m pip install -r requirements.txt
```

## Run Task 1
```bash
python task1_preprocessing.py
```

## Run Task 2
```bash
python task2_visualization.py
```

## Run tests
```bash
pytest -q
```

Both scripts create synthetic data when `data/bookings.csv` is missing. The scripts benchmark 110,000 rows and report elapsed time. The data is synthetic, not real customer information.
