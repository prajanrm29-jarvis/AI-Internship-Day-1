# Day 25 – Task 1: Conda & Jupyter Notebook Setup
## Personal Finance Tracker

**Description:** Set up a clean, reproducible Python environment for a student personal-finance tracker. The workspace supports transaction-data analysis, notebooks, and timing tests for datasets of 65,000+ rows. All example transactions are synthetic.

### Windows setup (Anaconda Prompt)
```bash
conda create -n finance_tracker python=3.11 -y
conda activate finance_tracker
python -m pip install -r requirements.txt
python -m ipykernel install --user --name finance_tracker --display-name "Python (finance_tracker)"
jupyter lab
```
Run these commands from this folder. In JupyterLab, choose **Python (finance_tracker)**.

### One-command run
```bash
python setup_check.py
```
### Files
- `setup_check.py` checks package imports, creates 65,000 sample rows, and reports elapsed time.
- `environment.yml` records the Conda environment.
- `requirements.txt` lists Python packages.
- `tests/` contains setup checks.

### Safety and scope
This is an educational record-keeping and data-analysis project. It does not connect to bank accounts, collect credentials, recommend investments, or provide financial advice.
