
import json
import os
import time
import numpy as np
import pandas as pd

from preprocessing import preprocess_data


def create_sample_data(size, random_state):
    if size < 20:
        raise ValueError("Dataset size must be at least 20")

    rng = np.random.default_rng(random_state)

    data = pd.DataFrame({
        "age": rng.integers(18, 80, size),
        "wait_days": rng.integers(0, 30, size),
        "appointment_duration": rng.integers(10, 90, size),
        "department": rng.choice(
            ["Cardiology", "Neurology", "General", "Dental"],
            size
        ),
        "appointment_type": rng.choice(
            ["Regular", "Emergency", "Follow-up"],
            size
        ),
        "no_show": rng.integers(0, 2, size)
    })

    if size >= 20:
        data.loc[0, "age"] = np.nan
        data.loc[1, "department"] = None
        data.loc[2, "wait_days"] = 150
        data.loc[3, "appointment_duration"] = np.nan

    return data


def main():
    start_time = time.perf_counter()

    with open("config.json", "r") as file:
        config = json.load(file)

    data = create_sample_data(
        config["dataset_size"],
        config["random_state"]
    )

    output_dir = config["output_directory"]
    os.makedirs(output_dir, exist_ok=True)

    data.to_csv(
        os.path.join(output_dir, "raw_appointments.csv"),
        index=False
    )

    train_data, test_data, preprocessing_time = preprocess_data(
        data,
        test_size=config["test_size"],
        random_state=config["random_state"],
        factor=config["outlier_factor"]
    )

    train_data.to_csv(
        os.path.join(output_dir, "train_data.csv"),
        index=False
    )

    test_data.to_csv(
        os.path.join(output_dir, "test_data.csv"),
        index=False
    )

    total_time = time.perf_counter() - start_time

    timing = {
        "preprocessing_time_seconds": preprocessing_time,
        "total_execution_time_seconds": total_time,
        "training_rows": len(train_data),
        "testing_rows": len(test_data),
        "processed_features": len(train_data.columns) - 1
    }

    with open(
        os.path.join(output_dir, "execution_report.json"),
        "w"
    ) as file:
        json.dump(timing, file, indent=4)

    print("Hospital Appointment Preprocessing Completed!")
    print("Training records:", len(train_data))
    print("Testing records:", len(test_data))
    print("Processed features:", len(train_data.columns) - 1)
    print(f"Preprocessing time: {preprocessing_time:.6f} seconds")
    print(f"Total execution time: {total_time:.6f} seconds")
    print("Output folder:", output_dir)


if __name__ == "__main__":
    main()