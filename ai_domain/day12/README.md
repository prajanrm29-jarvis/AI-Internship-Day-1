# Day 12 Task 2 — Transformers Pipeline

## Overview
A Hugging Face Transformers text-generation pipeline that creates a sample hospital appointment message. This is a learning demo only. It does not access hospital systems, verify availability, or book appointments.

## Files
- `day12_task2_transformers.ipynb` — Jupyter notebook
- `app.py` — pipeline setup, input validation, and generation
- `config.json` — model and generation settings
- `tests/` — tests using a fake pipeline (no model download required)
- `design_notes.md` — design and privacy notes
- `trade_off_report.md` — trade-offs, limits, and improvements
- `.github/workflows/tests.yml` — tests on every push and pull request

## Setup (Anaconda Prompt)
```bash
conda create -n day12_transformers python=3.11 -y
conda activate day12_transformers
python -m pip install -r requirements.txt
python -m ipykernel install --user --name day12_transformers --display-name "Python (day12_transformers)"
jupyter lab
```
Open `day12_task2_transformers.ipynb` and choose the `Python (day12_transformers)` kernel.

## Run from Anaconda Prompt
```bash
python app.py
```
The first run downloads the model and needs an internet connection. The model is cached for later runs.

## Tests
```bash
pytest -v
```
Tests use a fake pipeline, so they do not need to download the language model.

## Measured result
After running the notebook or app, record:
- Model: `sshleifer/tiny-gpt2`
- Generation time: **[enter the actual seconds printed by your run]**

## Privacy and security
Use synthetic text only. Never enter patient names, contact details, medical records, or credentials. Do not commit secrets or private data.
