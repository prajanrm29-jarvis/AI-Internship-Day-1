from pathlib import Path
import json
import numpy as np

CONFIG_PATH = Path(__file__).resolve().parents[1] / "config.json"


def load_config():
    with CONFIG_PATH.open("r", encoding="utf-8") as file:
        return json.load(file)


def calculate_booking_totals(prices, quantities, discount_rate=0.0, fee_rate=0.0):
    prices = np.asarray(prices, dtype=float)
    quantities = np.asarray(quantities, dtype=int)

    if prices.ndim != 1 or quantities.ndim != 1:
        raise ValueError("Prices and quantities must be one-dimensional arrays.")
    if prices.size != quantities.size:
        raise ValueError("Prices and quantities must have the same length.")
    if np.any(~np.isfinite(prices)) or np.any(prices < 0):
        raise ValueError("Prices must be finite, non-negative numbers.")
    if np.any(quantities < 0):
        raise ValueError("Quantities cannot be negative.")
    if not 0 <= discount_rate <= 1:
        raise ValueError("Discount rate must be between 0 and 1.")
    if fee_rate < 0:
        raise ValueError("Fee rate cannot be negative.")

    subtotal_by_type = prices * quantities
    subtotal = float(np.sum(subtotal_by_type))
    discount = subtotal * discount_rate
    service_fee = (subtotal - discount) * fee_rate
    total = subtotal - discount + service_fee

    return {
        "subtotal_by_type": subtotal_by_type,
        "subtotal": round(subtotal, 2),
        "discount": round(discount, 2),
        "service_fee": round(service_fee, 2),
        "total": round(total, 2),
    }


def main():
    config = load_config()
    ticket_types = np.array(["Regular", "Premium", "VIP"])
    prices = np.array([500, 900, 1500], dtype=float)
    quantities = np.array([2, 1, 1], dtype=int)

    result = calculate_booking_totals(
        prices,
        quantities,
        config["discount_rate"],
        config["service_fee_rate"],
    )

    print("EVENT TICKET BOOKING SUMMARY")
    for name, quantity, line_total in zip(
        ticket_types, quantities, result["subtotal_by_type"]
    ):
        print(f"{name}: {quantity} ticket(s) = Rs. {line_total:.2f}")
    print(f"Subtotal: Rs. {result['subtotal']:.2f}")
    print(f"Discount: Rs. {result['discount']:.2f}")
    print(f"Service fee: Rs. {result['service_fee']:.2f}")
    print(f"Final total: Rs. {result['total']:.2f}")


if __name__ == "__main__":
    main()
