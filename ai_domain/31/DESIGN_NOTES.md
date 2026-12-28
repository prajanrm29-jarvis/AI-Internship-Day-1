# Design notes
- A seeded generator creates balanced synthetic positive and negative review phrases.
- TF-IDF converts text into weighted unigram and bigram features.
- LinearSVC performs the binary classification.
- Stratified train/test splitting preserves the label balance.
- Weighted precision, recall, F1, and accuracy are reported.
