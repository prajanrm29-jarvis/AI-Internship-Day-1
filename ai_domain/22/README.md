# Day 22 – Student Attendance Portal (Both Tasks)

This project combines:
1. **Task 1 – Pandas Data Pre-processing:** clean, validate, encode, and split a 50,000+ row attendance dataset.
2. **Task 2 – Exploratory Data Visualizations:** generate attendance distribution, course comparison, correlation heatmap, and boxplot charts.

## Dataset
`data/attendance_raw.csv` contains 50,050 synthetic rows, including controlled missing values, out-of-range attendance values, and duplicate student records for testing. It contains no real student information.

## Setup (Windows / Anaconda Prompt)
```bash
conda create -n day22_attendance python=3.11 -y
conda activate day22_attendance
pip install -r requirements.txt
```

## Run both tasks with one command
From the project root:
```bash
python run_all.py
```

## Run in JupyterLab
```bash
jupyter lab
```
Open `notebooks/Day22_Task1_Pandas_Preprocessing.ipynb` and then
`notebooks/Day22_Task2_Exploratory_Visualizations.ipynb`.

## Run tests
```bash
pytest -v
```

## Outputs
- `outputs/attendance_clean.csv`
- `outputs/preprocessing_summary.csv`
- `outputs/train.csv` and `outputs/test.csv`
- `outputs/preprocessing_timing.txt`
- `outputs/charts/*.png`
- `outputs/visualization_timing.csv`

## Validation and edge cases
Checks for missing columns, empty inputs, invalid data types, duplicates, missing numeric values, out-of-range attendance, and invalid train/test split sizes.

## Security and privacy
The included dataset is synthetic. Do not add real student names, registration numbers, or private institutional records to a public repository. Keep credentials and private data out of Git.

## Design notes and trade-offs
See `reports/design_notes.md` and `reports/trade_offs.md`.
