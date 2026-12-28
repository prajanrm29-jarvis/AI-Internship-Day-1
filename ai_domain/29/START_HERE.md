# Day 29 – Job Board Platform

This package contains both Day 29 tasks.

## Task 1 – Conda & Jupyter Notebook setup
1. Open Anaconda Prompt (or Miniconda Prompt).
2. Change directory into `Task_1_Conda_Jupyter`.
3. Run `conda env create -f environment.yml`.
4. Run `conda activate job-board-day29`.
5. Run `python -m pip install -r requirements.txt`.
6. Run `jupyter lab` and open `job_board_data_pipeline.ipynb`.
7. Run the notebook cells from top to bottom.

If Conda is not installed, install Miniconda for Windows x86_64 first. Do not reinstall it every time; reopen Anaconda Prompt and activate the environment.

## Task 2 – NumPy Vector Calculations
1. Open VS Code in `Task_2_NumPy`.
2. Create and activate a Python environment, then install requirements:
   `python -m pip install -r requirements.txt`
3. Run:
   `python main.py`
4. Run tests:
   `python -m unittest discover -s tests -v`

Both tasks use synthetic job-board data only. The scripts generate 85,000 records and report elapsed processing time. No real personal information is included.
