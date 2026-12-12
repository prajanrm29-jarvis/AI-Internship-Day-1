# Trade-offs Report
TF-IDF represents review text as weighted terms and LinearSVC learns class boundaries for positive, negative and neutral sentiment. A stratified test split is used. Accuracy and per-class precision, recall and F1-score are reported alongside a confusion matrix and measured runtime.

The generated corpus is based on repeated synthetic templates. Strong results on it do not prove the model understands real customer language. Production use requires representative human-labelled reviews, privacy controls, language coverage, checks for sarcasm and spelling variation, and ongoing evaluation.
