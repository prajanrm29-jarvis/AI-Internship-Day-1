# Design Notes – Sentiment Classification

- Text processing: TF-IDF with unigrams and bigrams.
- Classifier: Linear Support Vector Machine by default; Decision Tree is an alternative.
- Labels: positive, negative and neutral.
- Split: stratified 80/20 train/test split.
- Metrics: accuracy, confusion matrix and precision/recall/F1 report.
- Scale: 75,000 generated rows by default, configurable in `config.json`.
- Edge cases: invalid model choice, too few rows, missing columns/values and insufficient classes.
- Limitation: synthetic template data is predictable and is not representative of all real-world finance text.
