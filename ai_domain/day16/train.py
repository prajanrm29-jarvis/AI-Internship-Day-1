import json, random, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from model import DigitMLP

def main():
    cfg = json.loads(Path("config.json").read_text(encoding="utf-8"))
    if not 1 <= cfg["train_records"] <= 60000:
        raise ValueError("train_records must be between 1 and 60000")
    random.seed(cfg["seed"]); np.random.seed(cfg["seed"]); torch.manual_seed(cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    transform = transforms.ToTensor()
    train_all = datasets.MNIST(cfg["data_dir"], train=True, download=True, transform=transform)
    test_data = datasets.MNIST(cfg["data_dir"], train=False, download=True, transform=transform)
    train_data = Subset(train_all, range(cfg["train_records"]))
    train_loader = DataLoader(train_data, batch_size=cfg["batch_size"], shuffle=True, num_workers=0)
    test_loader = DataLoader(test_data, batch_size=cfg["batch_size"], shuffle=False, num_workers=0)
    model = DigitMLP(cfg["hidden_size"]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["learning_rate"])
    loss_fn = nn.CrossEntropyLoss()
    start = time.perf_counter()
    for epoch in range(cfg["epochs"]):
        model.train(); total_loss = 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(images), labels)
            loss.backward(); optimizer.step()
            total_loss += loss.item()
        print(f"Epoch {epoch+1}/{cfg['epochs']} loss={total_loss/len(train_loader):.4f}")
    seconds = time.perf_counter() - start
    model.eval(); correct = total = 0
    with torch.no_grad():
        for images, labels in test_loader:
            pred = model(images.to(device)).argmax(1).cpu()
            correct += (pred == labels).sum().item(); total += len(labels)
    accuracy = 100 * correct / total
    out = Path(cfg["output_dir"]); out.mkdir(exist_ok=True, parents=True)
    torch.save(model.state_dict(), out/"digit_mlp.pth")
    metrics = {"training_records":len(train_data),"test_records":total,
        "test_accuracy_percent":round(accuracy,2),"training_seconds":round(seconds,2),
        "epochs":cfg["epochs"],"device":str(device)}
    (out/"metrics.json").write_text(json.dumps(metrics,indent=2),encoding="utf-8")
    print(json.dumps(metrics, indent=2))

if __name__ == "__main__":
    main()
