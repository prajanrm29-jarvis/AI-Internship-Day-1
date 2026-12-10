import torch
import torch.nn as nn

class HospitalDigitMLP(nn.Module):
    def __init__(self, hidden_size=128, num_classes=10):
        super().__init__()
        if not isinstance(hidden_size, int) or hidden_size <= 0:
            raise ValueError("hidden_size must be a positive integer")
        if num_classes != 10:
            raise ValueError("MNIST requires 10 output classes")
        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(784, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes)
        )

    def forward(self, images):
        if not isinstance(images, torch.Tensor):
            raise TypeError("Input must be a PyTorch tensor")
        if images.ndim == 4 and tuple(images.shape[1:]) != (1, 28, 28):
            raise ValueError("Expected image shape (N, 1, 28, 28)")
        if images.ndim == 2 and images.shape[1] != 784:
            raise ValueError("Expected flattened input with 784 features")
        if images.ndim not in (2, 4):
            raise ValueError("Input must be a batch of images or flattened images")
        return self.network(images)
