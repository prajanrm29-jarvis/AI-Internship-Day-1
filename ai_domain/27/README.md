# Task 2 – Classification Sentiments

## Objective
Classify finance transaction descriptions into positive, negative or neutral sentiment. Examples include refunds and cashback (positive), fees and declined payments (negative), and routine bills (neutral).

## Run
```bash
python -m pip install -r requirements.txt
python finance_sentiment.py
```

The default configuration generates 75,000 synthetic transaction descriptions. The default classifier is Linear SVM. Change `model` in `config.json` to `decision_tree` to use a Decision Tree classifier.

## Outputs
- `outputs/metrics.json`: accuracy, confusion matrix, classification report and runtime.
- `outputs/predictions.csv`: actual and predicted labels.
- `outputs/sample_sentiment_data.csv`: first 1,000 generated records.

## Tests
```bash
python -m pytest -v
```

## Important note
This is a learning demonstration. Sentiment labels are generated from example templates, so high accuracy on this synthetic dataset does not prove performance on real bank descriptions. Real transaction descriptions may need human-labelled training examples.
