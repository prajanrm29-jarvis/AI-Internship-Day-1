# Day 13 – Task 2: NumPy Vector Calculations
## E-commerce Product Catalogue

### Objective
Use NumPy to perform vectorized calculations, linear transformations, dot products, and multidimensional array operations for 5,000 sample product records.

### Features
- Generates reproducible product arrays.
- Calculates inventory value using element-wise vector multiplication.
- Normalizes product prices.
- Applies a 3×3 linear transformation to feature vectors.
- Uses dot products to calculate weighted feature scores.
- Reshapes feature data into a 3D array.
- Measures calculation runtime.
- Includes validation, tests, and GitHub Actions.

### Setup
```bash
conda create -n day13_numpy python=3.11 -y
conda activate day13_numpy
python -m pip install -r requirements.txt
python -m ipykernel install --user --name day13_numpy --display-name "Python (day13_numpy)"
jupyter lab
```
Open `day13_task2.ipynb` and choose the `Python (day13_numpy)` kernel.

### Run
```bash
python run_app.py
```

### Tests
```bash
pytest -v
```

### Performance
The notebook measures the calculation stage using `time.perf_counter()`. Run it locally and record your measured value.

- Records processed: 5,000
- Measured calculation runtime: ______ seconds

### Outputs
- `numpy_results.csv`
- `inventory_chart.png`
- `timing_results.csv`

### Limitations
The product data is generated for demonstration. The feature vectors and weights are illustrative, not real product-ranking criteria.
