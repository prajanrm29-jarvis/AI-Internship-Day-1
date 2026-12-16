# Design Notes
- Text features: TF-IDF unigrams and bigrams.
- Default classifier: LinearSVC; alternative: DecisionTreeClassifier via config.json.
- Classes: positive, negative, neutral.
- Metrics: accuracy, weighted precision, recall, F1 and confusion matrix.
- Validation: schema, minimum records, valid split, model name, non-empty text and multiple classes.
- Trade-off: Linear SVM is a strong baseline for sparse text; a single tree is easier to inspect but can generalize less well.
- Next: test on diverse human-labelled reviews and inspect class-wise errors.
