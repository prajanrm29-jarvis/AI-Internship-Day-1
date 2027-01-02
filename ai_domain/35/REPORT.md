# Day 35 – Submission Report

## Task 1: Scikit-learn Regression
- **Objective:** predict illustrative event ticket prices.
- **Features:** event popularity, venue capacity and days until event.
- **Model:** Scikit-learn LinearRegression.
- **Evaluation:** Mean Squared Error (MSE) and R² score.
- **Scale:** configurable synthetic dataset, 95,000 records by default.
- **Limitation:** sample prices are generated from a simple formula and are not real ticket-market data.

## Task 2: Sentiment Classification
- **Objective:** classify event-related feedback as positive or negative.
- **Text processing:** TF-IDF features with unigrams and bigrams.
- **Model:** Linear Support Vector Machine (LinearSVC).
- **Evaluation:** accuracy, precision, recall and F1-score.
- **Scale:** configurable synthetic text dataset, 95,000 records by default.
- **Limitation:** the small set of repeated sample phrases is only for demonstrating the pipeline. It is not representative of real customer language.

## Reliability, testing and security
- Input settings are externalized in `.env`.
- Tests check dataset sizes, labels and model predictions.
- GitHub Actions runs tests on every push and pull request.
- Do not commit secrets, private customer feedback or `.env`.

## Trade-offs
Linear regression is fast and interpretable but cannot model complex pricing behaviour. TF-IDF + LinearSVC is lightweight and suitable for a baseline, but does not understand context or sarcasm. Real deployment needs representative, consented data and ongoing evaluation.
