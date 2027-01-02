# Day 36 – Submission Report

## Task 1 – PyTorch Multilayer Perceptron
- Objective: classify handwritten digits from MNIST.
- Input: 28×28 grayscale images.
- Architecture: Flatten → Dense(256) → ReLU → Dropout → Dense(128) → ReLU → Dense(10).
- Training: Adam optimizer and cross-entropy loss.
- Output: test accuracy, actual record counts, elapsed time, saved model.
- Dataset accuracy note: MNIST contains 60,000 training and 10,000 test images, not 120,000 unique records.

## Task 2 – Transformers Pipeline Usage
- Objective: generate sample responses to event-ticket support prompts.
- Uses Hugging Face text-generation pipeline and `sshleifer/tiny-gpt2` by default.
- Runs 120,000 synthetic prompts in configurable batches and reports elapsed time/throughput.
- Generated text is a demonstration only; do not use it as trusted customer advice without review.

## Tests, reliability and security
- Positive configuration checks and negative-index validation.
- Tests are in task-specific test files and `tests/`.
- GitHub Actions runs pytest on every push and pull request.
- Do not commit `.env`, credentials, customer data or downloaded model files.

## Trade-offs
A small model reduces download and memory requirements but has limited output quality. Larger batches may improve throughput but consume more RAM/VRAM. CPU execution is supported but may be slow.
