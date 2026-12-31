# Day 32 Submission Report

## Task 1 – PyTorch Multilayer Perceptron
Implemented a feed-forward neural network with 784 input features, a 256-unit hidden layer, ReLU activation, dropout, and 10 output classes. Trained with MNIST, Adam, and cross-entropy. The script reports test accuracy and elapsed time and saves `mnist_mlp.pt`.

**Scale note:** MNIST has 60,000 official training examples, not 100,000. The implementation uses the full available training split rather than duplicating records.

## Task 2 – Transformers Pipeline Usage
Created 100,000 synthetic job-board prompts and used the Hugging Face `distilgpt2` text-generation pipeline to generate sample job descriptions. Prompts and generated outputs are saved as CSV files.

**Runtime note:** Generating 100,000 outputs locally may be slow. The default is 25 generated outputs; set `GENERATION_LIMIT` to change this. First run downloads model files.

## Validation
Positive integer settings are checked. The prompt builder is covered by a unit test. Review generated text for correctness and bias before real use.
