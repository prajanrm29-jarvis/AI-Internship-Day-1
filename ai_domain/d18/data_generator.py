import numpy as np
import pandas as pd

def make_food_delivery_data(n_rows=30000, seed=42):
    """Create reproducible synthetic food-delivery records for demonstration."""
    if not isinstance(n_rows, int) or n_rows <= 0:
        raise ValueError("n_rows must be a positive integer")
    rng = np.random.default_rng(seed)
    cities = np.array(["Chennai", "Bengaluru", "Hyderabad", "Mumbai", "Pune"])
    zones = np.array(["Central", "North", "South", "East", "West"])
    weather = np.array(["Clear", "Rain", "Cloudy", "Hot"])
    vehicle = np.array(["Bike", "Scooter", "Bicycle", "Car"])
    payment = np.array(["UPI", "Card", "Cash", "Wallet"])
    distance = rng.gamma(shape=2.2, scale=2.3, size=n_rows).clip(0.5, 25)
    prep = rng.normal(18, 5, n_rows).clip(5, 45)
    traffic = rng.choice(["Low", "Medium", "High"], n_rows, p=[.3, .48, .22])
    weather_values = rng.choice(weather, n_rows, p=[.55, .18, .2, .07])
    traffic_delay = np.select([traffic == "Low", traffic == "Medium", traffic == "High"], [2, 7, 14])
    rain_delay = np.where(weather_values == "Rain", 8, 0)
    delivery = 12 + distance * 3.1 + prep * .55 + traffic_delay + rain_delay + rng.normal(0, 4, n_rows)
    delivery = np.maximum(delivery, 8)
    rating = np.clip(np.rint(5.2 - (delivery - 30) / 30 + rng.normal(0, .7, n_rows)), 1, 5)
    order_value = rng.normal(420, 150, n_rows).clip(80, 1800)
    df = pd.DataFrame({
        "order_id": np.arange(100001, 100001+n_rows),
        "city": rng.choice(cities, n_rows),
        "zone": rng.choice(zones, n_rows),
        "weather": weather_values,
        "vehicle": rng.choice(vehicle, n_rows),
        "payment_method": rng.choice(payment, n_rows),
        "traffic_level": traffic,
        "distance_km": distance.round(2),
        "prep_time_min": prep.round(1),
        "delivery_time_min": delivery.round(1),
        "order_value_inr": order_value.round(2),
        "customer_rating": rating.astype(int)
    })
    # Add a small, controlled amount of missing data and outliers for cleaning practice.
    for col in ["weather", "payment_method", "prep_time_min", "customer_rating"]:
        idx = rng.choice(n_rows, size=max(1, n_rows // 200), replace=False)
        df.loc[idx, col] = np.nan
    outlier_idx = rng.choice(n_rows, size=max(1, n_rows // 500), replace=False)
    df.loc[outlier_idx, "delivery_time_min"] *= 4
    return df
