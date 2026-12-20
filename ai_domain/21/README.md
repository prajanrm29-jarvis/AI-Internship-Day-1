# Day 21 – Student Attendance Portal

This submission contains two independent tasks for a Student Attendance Portal:
1. **Task 1 – Conda & Jupyter Notebook Setup:** reproducible environment, data validation, and a 45,000-record attendance data pipeline.
2. **Task 2 – NumPy Vector Calculations:** fast vectorized attendance percentages, eligibility flags, and summary statistics.

## Requirements
- Python 3.11+
- Conda or Miniconda (recommended)
- Windows, macOS, or Linux

## Quick start
Open Anaconda Prompt / terminal in this folder:

```bash
conda env create -f environment.yml
conda activate day21_attendance
python -m pip install -r requirements.txt
python run_all.py
```

To launch JupyterLab:

```bash
jupyter lab
```

Open the relevant notebook in `task1/` or `task2/`.

## Tests
```bash
pytest -v
```

## Data and privacy
The included sample data is synthetic and contains no real student identities. Do not place real student personal data in public repositories. Keep real names, registration numbers, and contact details out of logs and test fixtures.

## Output
The command creates summary CSV files under `outputs/`. The scripts are designed to work with the included synthetic 45,000-row dataset.
