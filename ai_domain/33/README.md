# Day 33 – Event Ticket Booking

This folder contains both Day 33 tasks.

## Task 1 – Conda & Jupyter Notebook Setup
Create an isolated Conda environment and run the notebook in JupyterLab.

## Task 2 – NumPy Vector Calculations
Use NumPy arrays to manage ticket prices, quantities, discounts, and booking totals.

## Requirements
- Python 3.10+
- NumPy
- JupyterLab
- pytest (for tests)

## Setup
```bash
conda env create -f environment.yml
conda activate event-ticket-booking
jupyter lab
```

If you do not use Conda, create a virtual environment and install:
```bash
python -m pip install -r requirements.txt
```

## Run the application
```bash
python src/ticket_calculations.py
```

## Run tests
```bash
pytest -q
```

## Design notes
- Ticket prices and quantities are represented as NumPy arrays.
- Input validation prevents negative quantities and invalid prices.
- Calculations are vectorized instead of using repeated loops.
- Configuration values are stored in `config.json`, outside the Python source.
