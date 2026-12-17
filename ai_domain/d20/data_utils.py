import numpy as np
import pandas as pd

REQUIRED = ["order_id","restaurant","delivery_area","status","delay_minutes","customer_note"]

def make_delivery_records(count=40000, seed=42):
    if not isinstance(count,int) or count <= 0:
        raise ValueError("count must be a positive integer")
    rng=np.random.default_rng(seed)
    restaurants=np.array(["Spice Route","Green Bowl","Urban Pizza","Dosa Corner","Noodle House"])
    areas=np.array(["Tambaram","Guduvanchery","Chromepet","Pallavaram","Vandalur"])
    statuses=np.array(["Delivered","Preparing","Picked up","Delayed"])
    notes=np.array(["Contactless delivery requested.","Restaurant is preparing the order.",
                    "Rider is on the way.","Traffic may affect arrival time.",
                    "Order delivered successfully."])
    return pd.DataFrame({
        "order_id":np.arange(1,count+1),
        "restaurant":rng.choice(restaurants,count),
        "delivery_area":rng.choice(areas,count),
        "status":rng.choice(statuses,count,p=[.58,.16,.18,.08]),
        "delay_minutes":rng.integers(0,46,count),
        "customer_note":rng.choice(notes,count)
    })

def validate_records(frame):
    if not isinstance(frame,pd.DataFrame): raise TypeError("Expected a pandas DataFrame")
    missing=set(REQUIRED)-set(frame.columns)
    if missing: raise ValueError(f"Missing columns: {sorted(missing)}")
    if frame.empty: raise ValueError("Dataset must not be empty")
    if frame[REQUIRED].isna().any().any(): raise ValueError("Required fields cannot be missing")
    if (frame["delay_minutes"]<0).any(): raise ValueError("Delay cannot be negative")
    return True

def build_prompt(frame):
    validate_records(frame)
    counts=frame["status"].value_counts().to_dict()
    avg=float(frame["delay_minutes"].mean())
    area=str(frame["delivery_area"].mode().iloc[0])
    return ("You are an assistant for a food delivery tracking dashboard. "
            f"The dataset has {len(frame)} orders. Status counts: {counts}. "
            f"Average recorded delay: {avg:.1f} minutes. Most common delivery area: {area}. "
            "Write a short cautious operational summary and one improvement suggestion. "
            "Do not invent order details.")
