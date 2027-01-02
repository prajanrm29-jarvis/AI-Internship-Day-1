# Day 35 – Event Ticket Booking (Both Tasks)

## Task 1: Scikit-learn Regression
Train a linear regression model to predict illustrative event ticket prices and evaluate it with Mean Squared Error (MSE).

## Task 2: Sentiment Classification
Train a simple TF-IDF + Support Vector Machine (SVM) model to classify short event-related comments as positive or negative.

## Setup
Python 3.10 or 3.11 is recommended.
```bash
python -m pip install -r requirements.txt
```

## Run
```bash
python task1_regression/train.py
python task2_sentiment/train.py
python -m pytest
```

Both tasks use small, clearly labelled sample datasets generated inside the code. They are learning demonstrations, not real market predictions or reliable analysis of actual customers. The scripts create 95,000 synthetic records by default and report elapsed time. Change settings in `.env` if needed.
