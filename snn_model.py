import torch
import torch.nn as nn
import torch.optim as optim
import snntorch as snn
from snntorch import surrogate

ACC_ENERGY = 0.9e-12  # Joules per accumulate (Horowitz model)
spike_grad = surrogate.fast_sigmoid(slope=25)


class SNN(nn.Module):
    def __init__(self, T=16):
        super().__init__()
        self.T = T

        self.fc1 = nn.Linear(28*28, 256)
        self.lif1 = snn.Leaky(beta=0.9, spike_grad=spike_grad)

        self.fc2 = nn.Linear(256, 10)
        self.lif2 = snn.Leaky(beta=0.9, spike_grad=spike_grad)

    def forward(self, x):
        batch_size = x.size(0)
        x = x.view(batch_size, -1)

        # Compatible with older snnTorch
        mem1 = self.lif1.init_leaky()
        mem2 = self.lif2.init_leaky()

        spk_out = []
        total_spikes = 0

        for _ in range(self.T):
            cur1 = self.fc1(x)
            spk1, mem1 = self.lif1(cur1, mem1)

            cur2 = self.fc2(spk1)
            spk2, mem2 = self.lif2(cur2, mem2)

            total_spikes += spk2.sum()
            spk_out.append(spk2)

        spk_out = torch.stack(spk_out)      # [T, B, 10]
        out = spk_out.mean(0)               # rate decoding

        return out, total_spikes


def build_snn(T=16):
    return SNN(T)


def train_model(model, train_loader, test_loader, epochs=30, lr=0.001):
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    for epoch in range(epochs):
        model.train()
        correct, total = 0, 0

        for images, labels in train_loader:
            optimizer.zero_grad()
            outputs, _ = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

        print(f"[SNN] Epoch {epoch+1}/{epochs} | Accuracy: {100*correct/total:.2f}%")

    # ---------- TEST ----------
    model.eval()
    correct, total = 0, 0
    total_spikes = 0

    with torch.no_grad():
        for images, labels in test_loader:
            outputs, spikes = model(images)
            total_spikes += spikes.item()
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    final_acc = 100 * correct / total
    energy = total_spikes * ACC_ENERGY

    print(f"\nFinal SNN Test Accuracy: {final_acc:.2f}%")

    return {
        "accuracy": final_acc,
        "total_spikes": total_spikes,
        "energy_joules": energy
    }
