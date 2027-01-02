# Day 36 – Event Ticket Booking (Both Tasks)

## Task 1: PyTorch MLP
Train a small multilayer perceptron to classify MNIST handwritten digits.

## Task 2: Transformers Pipeline
Use a Hugging Face text-generation pipeline to generate sample event-ticket support responses.

## Setup
Install Python 3.10/3.11, then run:
```bash
python -m pip install -r requirements.txt
```
Copy `.env.example` to `.env` if you want to change settings.

## Run
```bash
python task1_mlp/train.py
python task2_transformers/generate.py
python -m pytest
```

Task 1 uses the real MNIST dataset (60,000 training and 10,000 test images); it does not fabricate 120,000 unique images. Task 2 creates 120,000 synthetic prompts by default, processes them in batches, and prints elapsed time and throughput. The first run downloads the dataset/model. CPU generation may take a long time.
