import torch
from torch import nn

class DeliveryDigitMLP(nn.Module):
    def __init__(self, hidden_size=128, num_classes=10):
        super().__init__()
        if not isinstance(hidden_size, int) or hidden_size <= 0:
            raise ValueError("hidden_size must be a positive integer")
        if num_classes != 10:
            raise ValueError("MNIST requires 10 output classes")
        self.net = nn.Sequential(nn.Flatten(), nn.Linear(784, hidden_size),
                                 nn.ReLU(), nn.Linear(hidden_size, 64),
                                 nn.ReLU(), nn.Linear(64, num_classes))
    def forward(self, x):
        if not isinstance(x, torch.Tensor):
            raise TypeError("Input must be a torch.Tensor")
        if x.ndim == 4 and tuple(x.shape[1:]) != (1, 28, 28):
            raise ValueError("Expected shape (N, 1, 28, 28)")
        if x.ndim == 2 and x.shape[1] != 784:
            raise ValueError("Expected 784 input features")
        if x.ndim not in (2, 4):
            raise ValueError("Input must be 2D or 4D")
        return self.net(x)
