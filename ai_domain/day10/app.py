
import json
import os
import time
import numpy as np
import pandas as pd

from visualization import (
    validate_data,
    create_correlation_plot,
    create_distribution_plots,
    create_department_plot
)


def create_sample_data(size, random_state):
    if not isinstance(size, int) or size < 10:
        raise ValueError(
            "Dataset size must be an integer of at least 10"
        )

    rng = np.random.default_rng(random_state)

    data = pd.DataFrame({
        "age": rng.integers(18, 80, size).astype(float),
        "wait_days": rng.integers(0, 30, size).astype(float),
        "appointment_duration": rng.integers(10, 90, size).astype(float),
        "department": rng.choice(
            ["Cardiology", "Neurology", "General", "Dental"],
            size
        ),
        "appointment_type": rng.choice(
            ["Regular", "Emergency", "Follow-up"],
            size
        )
    })

    data.loc[0, "age"] = np.nan
    data.loc[1, "wait_days"] = np.nan

    return data


def main():
    start_time = time.perf_counter()

    with open("config.json", "r") as file:
        config = json.load(file)

    data = create_sample_data(
        config["dataset_size"],
        config["random_state"]
    )

    validate_data(data)

    output_dir = config["output_directory"]
    os.makedirs(output_dir, exist_ok=True)

    data.to_csv(
        os.path.join(output_dir, "appointments.csv"),
        index=False
    )

    correlation = create_correlation_plot(
        data,
        output_dir
    )

    create_distribution_plots(data, output_dir)

    create_department_plot(data, output_dir)

    correlation.to_csv(
        os.path.join(output_dir, "correlation_results.csv")
    )

    execution_time = time.perf_counter() - start_time

    report = {
        "dataset_rows": len(data),
        "dataset_columns": len(data.columns),
        "execution_time_seconds": execution_time,
        "charts_created": 5
    }

    with open(
        os.path.join(output_dir, "execution_report.json"),
        "w"
    ) as file:
        json.dump(report, file, indent=4)

    print("Hospital Appointment Visualizations Completed!")
    print("Dataset shape:", data.shape)
    print("Charts created:", report["charts_created"])
    print(f"Execution time: {execution_time:.6f} seconds")
    print("Output directory:", output_dir)


if __name__ == "__main__":
    main()
