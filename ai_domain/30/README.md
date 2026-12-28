# Task 2 – Exploratory Data Visualizations

**Project:** Job Board Platform  
**Goal:** Explore 90,000 synthetic job postings using visualizations.

## Charts generated
- Job count by location.
- Salary distribution.
- Average salary by job title.
- Correlation heatmap for numeric features.

## Run
```bash
python -m pip install -r requirements.txt
python main.py
python -m unittest discover -s tests -v
```

PNG charts are saved in `outputs/`. The program prints summary statistics and elapsed time.
