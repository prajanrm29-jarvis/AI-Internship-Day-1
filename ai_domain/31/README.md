# Task 2 – Sentiment Classification

**Project:** Job Board Platform  
**Goal:** Classify short synthetic job-review messages as positive or negative using an SVM.

## Features
- Generate 95,000 synthetic job-review records.
- Validate text and labels.
- Convert text into TF-IDF features.
- Train a linear Support Vector Machine.
- Report accuracy, precision, recall, and F1 score.
- Save the trained pipeline and classification report.
- Measure execution time.

## Run
```bash
python -m pip install -r requirements.txt
python main.py
python -m unittest discover -s tests -v
```

Outputs are saved in `outputs/`. The generated phrases are intentionally simple and are only for demonstrating a machine-learning workflow.
