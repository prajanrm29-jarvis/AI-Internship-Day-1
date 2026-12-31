# Day 32 – Job Board Platform

## Setup in VS Code (Windows)
```powershell
py -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```
Run Task 1: `python task1_mlp/train_mlp.py`
Run Task 2: `python task2_transformers/generate_text.py`
Run tests: `python -m unittest discover -s tests -v`

Task 1 uses MNIST because the supplied task explicitly specifies MNIST. MNIST has 60,000 training records, so 100,000 unique training records are not available. Task 2 creates 100,000 synthetic job prompts but generates only 25 outputs by default to keep local execution manageable. Set `GENERATION_LIMIT` to increase it. First-time model/dataset downloads require internet.
