# Day 19 Task 2 – Sentiment Classification
Food Delivery Tracker · 35,000 synthetic reviews

Classifies review text as positive, negative or neutral using TF-IDF plus Linear SVM (default) or a Decision Tree.

## Run
```bash
python -m pip install -r requirements.txt
python run.py
pytest -v
```
Open `day19_task2_sentiment.ipynb` in JupyterLab and run all cells.

## Outputs
`outputs/metrics.csv` stores accuracy, weighted precision, recall, F1, record counts and runtime. `outputs/confusion_matrix.png` shows classification results.

## Quality and limitations
Includes config, input checks, automated tests and GitHub Actions. Reviews are synthetic templates and results are not representative of real customer sentiment. Use diverse, human-labelled reviews before any real deployment.
