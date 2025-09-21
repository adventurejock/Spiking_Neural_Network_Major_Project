import torch
import torch.nn as nn
import torch.optim as optim
import snntorch as snn
import snntorch.functional as SF
from snntorch import surrogate
from codecarbon import EmissionsTracker
import time
from fvcore.nn import FlopCountAnalysis

# --------- Surrogate Gradient ---------
spike_grad = surrogate.fast_sigmoid(slope=25)  # smooth approx for backprop

# --------- SNN Model ---------
class SNN(nn.Module):
    def __init__(self):
        super(SNN, self).__init__()
        self.fc1 = nn.Linear(28*28, 100)
        self.lif1 = snn.Leaky(beta=0.9, spike_grad=spike_grad)
        self.fc2 = nn.Linear(100, 10)
        self.lif2 = snn.Leaky(beta=0.9, spike_grad=spike_grad)

    def forward(self, x):
        x = x.view(-1, 28*28)           # Flatten input
        spk1, _ = self.lif1(self.fc1(x))  # first layer
        spk2, mem2 = self.lif2(self.fc2(spk1))  # second layer
        # mem2 = mem2.detach()
        return mem2                     # use membrane potential for classification

# --------- Build Model ---------
def build_snn():
    return SNN()

# --------- Train Function ---------
def train_model(model, train_loader, test_loader, epochs=10, lr=0.001):
    criterion = nn.CrossEntropyLoss()   # Surrogate gradient compatible cross-entropy
    optimizer = optim.Adam(model.parameters(), lr=lr)

    # Energy tracking
    tracker = EmissionsTracker()
    tracker.start()
    start_time = time.time()

    for epoch in range(epochs):
        model.train()
        total_loss, correct, total = 0, 0, 0

        for images, labels in train_loader:
            optimizer.zero_grad()

            model.lif1.reset_mem()  # reset state variables
            model.lif2.reset_mem()

            outputs = model(images)      # forward pass
            loss = criterion(outputs, labels)
            loss.backward()              # surrogate gradient handles differentiability
            optimizer.step()

            total_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

        acc = 100 * correct / total
        print(f"[SNN] Epoch {epoch+1}/{epochs} | Loss: {total_loss:.4f} | Accuracy: {acc:.2f}%")

    # --------- Test Accuracy ---------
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
    emissions = tracker.stop()  # returns float in kWh

    # Compute FLOPs for one dummy input
    dummy_input = torch.randn(1, 1, 28, 28)
    flops = FlopCountAnalysis(model, dummy_input).total()

    return {
        "accuracy": final_acc,
        "training_time": end_time - start_time,
        "flops": flops,
        "energy_kWh": emissions
    }
