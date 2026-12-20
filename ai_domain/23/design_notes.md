# Design notes

- **Use case:** classify portal feedback into positive, negative, or neutral.
- **Text features:** TF-IDF word unigrams and bigrams.
- **Classifier:** LinearSVC, as requested by the task's SVM option.
- **Split:** stratified 80/20 train/test split.
- **Scale:** 55,000 generated examples; timing saved in metrics.
- **Trade-off:** sparse linear models are fast and effective for text, but cannot understand context as deeply as transformer models.
- **Limitation:** synthetic template data is not representative of real student language. High test accuracy is not proof of production readiness.
- **Recommendation:** collect consented and anonymised feedback, label it with a clear rubric, then evaluate on a separate real-world test set.
