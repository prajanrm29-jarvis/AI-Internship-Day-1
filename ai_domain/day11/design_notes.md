# Design Notes

## Objective
Classify hospital appointment feedback into positive, negative, or neutral sentiment.

## Approach
- Convert feedback text into TF-IDF numerical features.
- Train a Linear Support Vector Classifier (LinearSVC).
- Use a stratified train/test split to retain class proportions.
- Report accuracy, a classification report, and elapsed training/evaluation time.

## Input validation
- Require `feedback` and `sentiment` columns.
- Reject empty datasets, missing values, blank feedback, unknown labels, and datasets with fewer than two classes.
- Reject blank or non-string prediction input.

## Limitations
- The included dataset is small and synthetic, created for demonstrating the workflow.
- Metrics from this sample are not evidence of real hospital performance.
- Real deployment requires consented, de-identified, representative feedback and human review.
- Sentiment labels can miss context, sarcasm, language variation, and mixed opinions.

## Configuration
Model settings are stored in `config.json`, outside the Python source code.
