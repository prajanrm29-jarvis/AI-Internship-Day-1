import time
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from config import BATCH_SIZE, EPOCHS, LEARNING_RATE
from model import DigitMLP

def main():
    start = time.perf_counter()
    transform = transforms.ToTensor()
    train = datasets.MNIST("data", train=True, download=True, transform=transform)
    test = datasets.MNIST("data", train=False, download=True, transform=transform)
    train_loader = DataLoader(train, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test, batch_size=BATCH_SIZE)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DigitMLP().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    loss_fn = nn.CrossEntropyLoss()
    for epoch in range(EPOCHS):
        model.train()
        loss_total = 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            optimizer.step()
            loss_total += loss.item()
        print(f"Epoch {epoch + 1}: average loss {loss_total / len(train_loader):.4f}")
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for x, y in test_loader:
            prediction = model(x.to(device)).argmax(1).cpu()
            correct += (prediction == y).sum().item()
            total += len(y)
    elapsed = time.perf_counter() - start
    torch.save(model.state_dict(), "task1_mlp/mnist_mlp.pt")
    print(f"Train records: {len(train):,}; test records: {len(test):,}")
    print(f"Test accuracy: {100 * correct / total:.2f}%")
    print(f"Elapsed time: {elapsed:.2f} seconds")
if __name__ == "__main__":
    main()
