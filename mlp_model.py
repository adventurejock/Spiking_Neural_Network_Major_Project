import torch
import torch.nn as nn
import torch.optim as optim
from codecarbon import EmissionsTracker
import time
from fvcore.nn import FlopCountAnalysis

# Define MLP
class MLP(nn.Module):
    def __init__(self):
        super(MLP, self).__init__()
        self.fc1 = nn.Linear(28*28, 256)
        self.fc2 = nn.Linear(256, 128)
        self.fc3 = nn.Linear(128, 10)

    def forward(self, x):
        x = x.view(-1, 28*28)
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        x = self.fc3(x)
        return x

def build_mlp():
    return MLP()

def train_model(model, train_loader, test_loader, epochs=10, lr=0.001):
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    tracker = EmissionsTracker()
    tracker.start()
    start_time = time.time()

    for epoch in range(epochs):
        model.train()
        total_loss = 0
        correct, total = 0, 0
        for images, labels in train_loader:
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

        acc = 100 * correct / total
        print(f"[MLP] Epoch {epoch+1}/{epochs} | Loss: {total_loss:.4f} | Accuracy: {acc:.2f}%")

    # Test
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for images, labels in test_loader:
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    final_acc = 100 * correct / total

    end_time = time.time()
    emissions = tracker.stop()

    # FLOPs (single inference)
    dummy_input = torch.randn(1, 1, 28, 28)
    flops = FlopCountAnalysis(model, dummy_input).total()

    return {
        "accuracy": final_acc,
        "training_time": end_time - start_time,
        "flops": flops,
        "energy_kWh": emissions
    }
