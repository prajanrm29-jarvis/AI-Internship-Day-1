# Day 23 – Task 2: Student Feedback Sentiment Classification

## Objective
Classify written feedback about a Student Attendance Portal into positive, negative, or neutral sentiment using Scikit-learn TF-IDF and a Linear Support Vector Machine (LinearSVC).

## Dataset and scale
The project creates **55,000 synthetic feedback records** locally and records elapsed time. The text is generated from example templates; it is not real student feedback.

## Files
- `config.json` – record count, seed, split and paths.
- `src/data.py` – dataset generation and validation.
- `src/train.py` – TF-IDF, LinearSVC, evaluation and saving.
- `predict.py` – classify a new feedback sentence after training.
- `tests/` – data validation tests.
- `.github/workflows/tests.yml` – tests on every push and pull request.

## Run
```bash
python -m pip install -r requirements.txt
python run.py
```

Try a prediction after training:
```bash
python predict.py "The attendance dashboard is clear and helpful"
```

## Outputs
`data/student_feedback.csv`, `outputs/feedback_sentiment.joblib`,
`outputs/metrics.json`, and `outputs/predictions.csv`.

## Checks and error handling
Rejects invalid record counts, missing columns, empty datasets, null values, blank feedback, and unknown labels. Prediction input must be non-empty text.

## Evaluation
Reports accuracy, per-class precision/recall/F1, confusion matrix and runtime. Runtime depends on the computer and installed libraries.

## Security and privacy
Only synthetic data is generated. Never commit identifiable student feedback or personal details. Load model files only from trusted sources.

## Design notes and trade-offs
TF-IDF converts text into weighted word features; LinearSVC is efficient for sparse text data. Template-generated text is useful for a reproducible demonstration but may produce unrealistically high accuracy. Real deployment requires a properly labelled, consented dataset and human review for ambiguous feedback.
