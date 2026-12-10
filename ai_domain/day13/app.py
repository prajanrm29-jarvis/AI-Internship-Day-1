import json
import time
from pathlib import Path
import numpy as np


def load_config(path="config.json"):
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def create_product_arrays(record_count=5000, seed=42):
    if not isinstance(record_count, int) or isinstance(record_count, bool):
        raise TypeError("record_count must be an integer")
    if record_count <= 0:
        raise ValueError("record_count must be greater than zero")
    if not isinstance(seed, int):
        raise TypeError("seed must be an integer")

    rng = np.random.default_rng(seed)
    prices = rng.uniform(50, 5000, size=record_count)
    quantities = rng.integers(0, 100, size=record_count)
    features = rng.normal(size=(record_count, 3))
    return prices, quantities, features


def validate_arrays(prices, quantities, features):
    prices = np.asarray(prices)
    quantities = np.asarray(quantities)
    features = np.asarray(features)

    if prices.ndim != 1 or quantities.ndim != 1:
        raise ValueError("Prices and quantities must be one-dimensional")
    if prices.size == 0 or quantities.size == 0:
        raise ValueError("Input arrays cannot be empty")
    if prices.shape != quantities.shape:
        raise ValueError("Prices and quantities must have matching lengths")
    if features.ndim != 2 or features.shape[0] != prices.size:
        raise ValueError("Features must be a 2D array with one row per product")
    if not np.isfinite(prices).all() or not np.isfinite(features).all():
        raise ValueError("Arrays must contain only finite numbers")
    if (prices < 0).any() or (quantities < 0).any():
        raise ValueError("Prices and quantities must be non-negative")
    return True


def calculate_catalogue(prices, quantities, features):
    validate_arrays(prices, quantities, features)

    prices = np.asarray(prices, dtype=float)
    quantities = np.asarray(quantities)
    features = np.asarray(features, dtype=float)

    inventory_values = prices * quantities
    normalized_prices = prices / max(float(prices.max()), 1.0)
    transformation = np.array([
        [1.0, 0.2, 0.0],
        [0.0, 1.0, 0.3],
        [0.1, 0.0, 1.0]
    ])
    transformed_features = features @ transformation
    category_weights = np.array([0.5, 0.3, 0.2])
    weighted_scores = transformed_features @ category_weights
    feature_tensor = transformed_features.reshape(-1, 1, 3)
    tensor_summary = feature_tensor.mean(axis=1)

    return {
        "inventory_values": inventory_values,
        "normalized_prices": normalized_prices,
        "transformed_features": transformed_features,
        "weighted_scores": weighted_scores,
        "feature_tensor": feature_tensor,
        "tensor_summary": tensor_summary
    }


def run_calculation(config_path="config.json"):
    config = load_config(config_path)
    prices, quantities, features = create_product_arrays(
        config["record_count"], config["random_seed"]
    )
    start = time.perf_counter()
    results = calculate_catalogue(prices, quantities, features)
    elapsed = time.perf_counter() - start

    output = config.get("output_file", "numpy_results.csv")
    matrix = np.column_stack((
        results["inventory_values"],
        results["normalized_prices"],
        results["weighted_scores"]
    ))
    np.savetxt(
        output, matrix, delimiter=",",
        header="inventory_value,normalized_price,weighted_score",
        comments=""
    )
    return results, elapsed, output
