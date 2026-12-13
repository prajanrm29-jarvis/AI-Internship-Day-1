# Day 16 Task 2 – Transformers Pipeline Usage

Create a synthetic 20,000-product catalogue and use a Hugging Face text-generation pipeline to draft descriptions.

## Setup (Anaconda Prompt)
```bash
conda create -n day16_transformers python=3.11 -y
conda activate day16_transformers
python -m pip install -r requirements.txt
python -m ipykernel install --user --name day16_transformers --display-name "Python (day16_transformers)"
jupyter lab
```
Open `day16_task2_transformers_pipeline.ipynb` and select the `Python (day16_transformers)` kernel. The first model run downloads the public model and needs internet access.

## Run
```bash
python generate.py
```
## Tests
```bash
pytest -v
```
The tests do not download the language model.

## 20,000-record performance note
The full 20,000-row catalogue is created and processed. By default, text is generated for 100 records so a CPU laptop can complete a demonstration in a more practical time. Increase `generation_records` in `config.json` up to 20,000 if desired; generation time depends on hardware and model download/cache status.

## Limitations
The default tiny GPT-2 model is for demonstration, not publication-ready product copy. Generated text may be repetitive or invent details. Review outputs before use and never replace verified catalogue facts with generated claims.
