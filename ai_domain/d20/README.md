# Day 20 Task 2 — Transformers Pipeline: Food Delivery Tracker

A Hugging Face text-generation pipeline that summarizes aggregate statistics from 40,000 synthetic delivery records.

## Setup (Windows)
```powershell
py -3.11 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Run
```powershell
python run.py
pytest -v
```
Open `day20_task2_transformers.ipynb` in JupyterLab for the data and prompt walkthrough. The first model run may need internet access to download weights. If unavailable, the configured deterministic fallback is used and clearly reported. Sample data is synthetic; do not insert real customer personal data.
