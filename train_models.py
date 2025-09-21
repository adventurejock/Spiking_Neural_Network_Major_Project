import torch
from mlp_model import build_mlp, train_model as train_mlp
from cnn_model import build_cnn, train_model as train_cnn
from snn_model import build_snn, train_model as train_snn
from data_loader import train_loader, test_loader
import pickle

# ---------- Train all models ----------
print("Training MLP...")
mlp = build_mlp()
mlp_metrics = train_mlp(mlp, train_loader, test_loader, epochs=10)
torch.save(mlp.state_dict(), "mlp.pth")

print("Training CNN...")
cnn = build_cnn()
cnn_metrics = train_cnn(cnn, train_loader, test_loader, epochs=10)
torch.save(cnn.state_dict(), "cnn.pth")

print("Training SNN...")
snn = build_snn()
snn_metrics = train_snn(snn, train_loader, test_loader, epochs=10)
torch.save(snn.state_dict(), "snn.pth")

# Save training metrics for later use
metrics = {
    "MLP": mlp_metrics,
    "CNN": cnn_metrics,
    "SNN": snn_metrics
}

with open("metrics.pkl", "wb") as f:
    pickle.dump(metrics, f)

print("\nTraining complete! Models and metrics saved.")
