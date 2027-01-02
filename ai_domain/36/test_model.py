import torch
from model import DigitMLP
def test_output_shape():
    assert DigitMLP()(torch.randn(3, 1, 28, 28)).shape == (3, 10)
def test_output_is_finite():
    assert torch.isfinite(DigitMLP()(torch.zeros(2, 1, 28, 28))).all()
