# Day 24 – Task 2: Transformers Pipeline

Use a Hugging Face text-generation pipeline to generate short messages related to a Student Attendance Portal.

## Dataset and scale
The project prepares 60,000 synthetic prompt records and saves them to `data/attendance_portal_prompts.csv`. By default, it generates sequences for 100 records to keep the first run practical. Change `generation_limit` to `60000` in `config.json` to generate text for every record; this may take a long time and use substantial compute. The metrics report the actual number of generated sequences.

## Run
```bash
python -m pip install -r requirements.txt
python run.py
```
The first run downloads `sshleifer/tiny-gpt2` and requires internet access. It is a small demonstration model; you may change `model_name` in config to another compatible text-generation model.

## Tests
```bash
pytest -q
```

## Outputs
- `data/attendance_portal_prompts.csv` – all 60,000 prompts.
- `outputs/generated_sequences.csv` – generated results for the configured limit.
- `outputs/metrics.json` – row counts, model, device and runtime.

## Validation and security
Checks the dataset, prompt text, generation limit and batch size. Only synthetic prompts are used. Never include names, registration numbers, grades or other private student information in prompts. Review generated messages before use.

## Design and trade-offs
The pipeline API simplifies pretrained model use. The tiny model reduces resource needs but may produce low-quality or repetitive text. The default limit prevents unexpectedly long first runs; full generation is configurable and should be benchmarked before deployment.
