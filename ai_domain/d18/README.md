# Day 18 – Task 2: Exploratory Data Visualizations (Food Delivery Tracker)

This project explores **30,000 synthetic food-delivery records** and creates charts to identify patterns and relationships.

## Visualizations
1. Correlation heatmap for numeric variables.
2. Distribution curves (histogram plus KDE) for delivery time, distance, preparation time and order value.
3. Box plot comparing delivery time across traffic levels.
4. Scatter plot of distance versus delivery time, coloured by traffic level.

## Run
```bash
python -m pip install -r requirements.txt
python visualize.py
python -m pytest -q
```
Open `day18_task2_visualizations.ipynb` in JupyterLab to explore the charts interactively.

## Outputs
The `outputs/` folder receives PNG charts, a correlation matrix CSV and runtime metrics JSON.

## Data and limitations
Data is generated locally and synthetically with a fixed seed. It does not represent a real company or customers. Correlation is not causation, and synthetic relationships should not be used for business decisions.
