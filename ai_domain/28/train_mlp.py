import json
import time
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms

DATA_DIR = Path("data")
BATCH_SIZE = 128
EPOCHS = 1
TARGET_RECORDS = 80_000
LEARNING_RATE = 0.001

class RepeatedDataset(Dataset):
    """Expose at least target_length items by cycling through a base dataset."""
    def __init__(self, base_dataset, target_length):
        if len(base_dataset) == 0:
            raise ValueError("Base dataset cannot be empty.")
        if target_length < 1:
            raise ValueError("Target length must be positive.")
        self.base_dataset = base_dataset
        self.target_length = target_length

    def __len__(self):
        return self.target_length

    def __getitem__(self, index):
        if index < 0 or index >= self.target_length:
            raise IndexError("Dataset index out of range.")
        return self.base_dataset[index % len(self.base_dataset)]

class DigitMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(28 * 28, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 10)
        )

    def forward(self, images):
        return self.network(images)

def train():
    torch.manual_seed(28)
    transform = transforms.ToTensor()
    train_base = datasets.MNIST(DATA_DIR, train=True, download=True, transform=transform)
    test_data = datasets.MNIST(DATA_DIR, train=False, download=True, transform=transform)
    train_data = RepeatedDataset(train_base, TARGET_RECORDS)

    train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_data, batch_size=BATCH_SIZE, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DigitMLP().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    loss_function = nn.CrossEntropyLoss()

    start_time = time.perf_counter()
    total_loss = 0.0
    total_seen = 0

    model.train()
    for epoch in range(EPOCHS):
        total_loss = 0.0
        total_seen = 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            predictions = model(images)
            loss = loss_function(predictions, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * labels.size(0)
            total_seen += labels.size(0)
        print(f"Epoch {epoch + 1}/{EPOCHS} - loss: {total_loss / total_seen:.4f}")

    training_seconds = time.perf_counter() - start_time

    model.eval()
    correct = 0
    tested = 0
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            predicted_labels = model(images).argmax(dim=1)
            correct += (predicted_labels == labels).sum().item()
            tested += labels.size(0)

    accuracy = correct / tested
    torch.save(model.state_dict(), "mnist_mlp.pt")
    metrics = {
        "requested_training_records": TARGET_RECORDS,
        "original_mnist_training_records": len(train_base),
        "epochs": EPOCHS,
        "training_seconds": round(training_seconds, 3),
        "test_records": tested,
        "test_accuracy": round(accuracy, 4),
        "device": str(device),
        "note": "The 80,000-item view cycles through 60,000 MNIST records; it does not create new independent examples."
    }
    Path("training_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    print("Saved model to mnist_mlp.pt")

if __name__ == "__main__":
    train()
