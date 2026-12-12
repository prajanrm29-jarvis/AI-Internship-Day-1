# Design Notes
- Input: product review text; labels: positive, negative, neutral.
- Features: TF-IDF unigrams and bigrams.
- Model: LinearSVC in a scikit-learn Pipeline.
- Split: stratified holdout to preserve class proportions.
- Validation: schema, nulls, non-empty strings, supported labels and prediction input.
- Metrics: accuracy, precision, recall, F1-score, confusion matrix and runtime.
- Trade-off: efficient sparse text classifier, but templates do not capture sarcasm, mixed sentiment or multilingual reviews.
- Next: evaluate on approved real reviews and monitor vocabulary drift.
