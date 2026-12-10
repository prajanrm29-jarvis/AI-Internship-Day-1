# Day 11 Task 2 — Sentiment Classification for Hospital Appointment Booking

## Overview
This project classifies patient feedback about hospital appointment booking as **positive**, **negative**, or **neutral**. It uses TF-IDF text features and a Linear Support Vector Machine classifier (`LinearSVC`).

## Project files
```text
Day11_Task2_Sentiment_Hospital_Appointment_Booking/
├── app.py
├── config.json
├── requirements.txt
├── design_notes.md
├── README.md
├── tests/
│   └── test_app.py
└── .github/
    └── workflows/
        └── tests.yml
```

## Setup (Anaconda Prompt)
```bash
conda create -n day11_sentiment python=3.11 -y
conda activate day11_sentiment
python -m pip install -r requirements.txt
python -m pip install ipykernel
python -m ipykernel install --user --name day11_sentiment --display-name "Python (day11_sentiment)"
jupyter lab
```

In JupyterLab, choose the **Python (day11_sentiment)** kernel.

## Run from Anaconda Prompt
Open Anaconda Prompt in this folder and run:
```bash
python app.py
```

## Run tests
```bash
pytest -v
```

## Notebook use
Create `day11_task2_sentiment.ipynb` in this folder. In its first cell run:
```python
from app import create_sample_data, load_config, train_and_evaluate, predict_sentiment

data = create_sample_data()
config = load_config()
model, metrics = train_and_evaluate(data, config)

print("Accuracy:", f"{metrics['accuracy']:.2%}")
print("Elapsed seconds:", metrics["elapsed_seconds"])
print(metrics["report"])
```

In the next cell:
```python
examples = [
    "The staff were helpful and the doctor was kind.",
    "My appointment was delayed and nobody informed me.",
    "My appointment is scheduled for Friday morning."
]
for feedback in examples:
    print(feedback, "->", predict_sentiment(model, feedback))
```

## Timing results
The program measures training plus evaluation time using `time.perf_counter()` and prints the result. Run `python app.py` on your computer, then add the exact displayed value here:

- Training + evaluation time: **[enter measured seconds]**
- Test accuracy on the included synthetic sample: **[enter displayed percentage]**

Do not treat the synthetic sample's accuracy as a real-world hospital performance measure.

## Security and privacy
- No credentials or API keys are needed.
- Do not commit real patient names, phone numbers, appointment IDs, medical records, or other personal information.
- Use only synthetic or properly de-identified data.

## GitHub Actions
A workflow in `.github/workflows/tests.yml` runs the test suite on every push and pull request.
