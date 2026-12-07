
import pandas as pd

REQUIRED_COLUMNS = [
    "appointment_id",
    "patient_name",
    "doctor",
    "appointment_date",
    "status"
]

def validate_appointments(data):
    if not isinstance(data, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame")

    if data.empty:
        raise ValueError("Appointment data cannot be empty")

    missing = set(REQUIRED_COLUMNS) - set(data.columns)

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    if data["appointment_id"].duplicated().any():
        raise ValueError("Duplicate appointment IDs found")

    if data[REQUIRED_COLUMNS].isnull().any().any():
        raise ValueError("Missing appointment values found")

    return True


def process_appointments(data):
    validate_appointments(data)

    result = data.copy()

    result["appointment_date"] = pd.to_datetime(
        result["appointment_date"],
        errors="raise"
    )

    result["status"] = result["status"].str.strip().str.title()

    return result.sort_values(
        by="appointment_date"
    ).reset_index(drop=True)
