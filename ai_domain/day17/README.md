# Day 17 Task 2 – NumPy Vector Calculations: Food Delivery Tracker

## Objective
Perform array transformations, dot products, and multi-dimensional NumPy operations on 25,000 synthetic food-delivery records and measure runtime.

## Setup (Anaconda Prompt)
```bash
conda create -n day_17_task_2_numpy_vector_calculations python=3.11 -y
conda activate day_17_task_2_numpy_vector_calculations
python -m pip install -r requirements.txt
python -m ipykernel install --user --name day_17_task_2_numpy_vector_calculations --display-name "Python (day_17_task_2_numpy_vector_calculations)"
jupyter lab
```
Open the notebook in `notebooks/` and select the matching kernel.

## Run from terminal
```bash
python vector_calculations.py
```

## Tests
```bash
pytest -v
```

The project uses synthetic educational data. Record the runtime printed on your own computer; it varies by hardware and environment.
