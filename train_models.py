import torch
import pickle

from mlp_model import build_mlp
from cnn_model import build_cnn
from snn_model import build_snn, train_model as train_snn
from data_loader import train_loader, test_loader

# ---------- LOAD EXISTING MODELS ----------
print("Loading trained MLP and CNN...")

mlp = build_mlp()
mlp.load_state_dict(torch.load("mlp.pth"))
mlp.eval()

cnn = build_cnn()
cnn.load_state_dict(torch.load("cnn.pth"))
cnn.eval()

# ---------- TRAIN ONLY SNN ----------
print("\nTraining SNN...")

snn = build_snn(T=16)   # change T later for experiments
snn_metrics = train_snn(snn, train_loader, test_loader, epochs=30)
torch.save(snn.state_dict(), "snn.pth")

# ---------- SAVE METRICS ----------
metrics = {
    "MLP": {"status": "pretrained"},
    "CNN": {"status": "pretrained"},
    "SNN": snn_metrics
}

with open("metrics.pkl", "wb") as f:
    pickle.dump(metrics, f)

print("\nSNN training complete. Metrics updated.")
