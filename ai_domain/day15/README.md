# Day 15 Task 2 – Classification Sentiments

A product-review sentiment classifier for the E-commerce Product Catalogue. Uses TF-IDF unigram/bigram features and a Linear Support Vector Classifier (LinearSVC) to classify reviews as positive, negative or neutral.

## Includes
- 15,000 synthetic review records
- Jupyter notebook and Python source
- Stratified train/test split
- Accuracy, precision, recall, F1-score and confusion matrix
- Runtime measurement, input validation and edge-case tests
- Config, saved model, reports and GitHub Actions

## Setup and run
```bash
python -m pip install -r requirements.txt
python run.py
python -m pytest -v
```
Open `day15_task2_sentiment.ipynb` in JupyterLab and run all cells.

**Limitations:** Reviews are synthetic template examples, not real customer feedback. Real deployment needs representative, permissioned and human-labelled reviews, language coverage and monitoring.
