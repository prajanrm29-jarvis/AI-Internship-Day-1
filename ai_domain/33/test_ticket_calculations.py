import numpy as np
import pytest
from src.ticket_calculations import calculate_booking_totals


def test_basic_booking_total():
    result = calculate_booking_totals([500, 900], [2, 1], 0.10, 0.05)
    assert result["subtotal"] == 1900.00
    assert result["discount"] == 190.00
    assert result["service_fee"] == 85.50
    assert result["total"] == 1795.50


def test_vectorized_line_totals():
    result = calculate_booking_totals([100, 200, 300], [1, 2, 3])
    assert np.array_equal(result["subtotal_by_type"], np.array([100, 400, 900]))


def test_rejects_negative_quantity():
    with pytest.raises(ValueError):
        calculate_booking_totals([100], [-1])


def test_rejects_mismatched_lengths():
    with pytest.raises(ValueError):
        calculate_booking_totals([100, 200], [1])


def test_rejects_invalid_discount():
    with pytest.raises(ValueError):
        calculate_booking_totals([100], [1], 1.5)
