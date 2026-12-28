# Day 28 – Task 2: Transformers Pipeline Usage (Personal Finance Tracker)

## Goal
Use a Hugging Face Transformers text-generation pipeline to generate a short, editable explanation for a Personal Finance Tracker. The demo uses a prompt containing fictional sample information only. It does not connect to a bank, access personal financial records, or provide financial advice.

## Setup
Python 3.10 or 3.11 is recommended.
```bash
python -m pip install transformers torch
```
For the first run, an internet connection is needed to download the model. The default model is `distilgpt2`; after download it is cached locally.

## Run
```bash
python generate_summary.py
```
Optional custom prompt:
```bash
python generate_summary.py "Summarize a fictional monthly budget with rent, groceries and transport."
```

## Tests
```bash
python -m unittest -v
```

## Notes
Text generation is probabilistic and can produce inaccurate statements. Treat its output as a draft; verify all amounts and facts yourself. Do not enter account numbers, passwords, or private banking information.
