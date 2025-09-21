import cv2
import torch
import torchvision.transforms as transforms
from mlp_model import build_mlp
from cnn_model import build_cnn
from snn_model import build_snn
from fvcore.nn import FlopCountAnalysis
from tabulate import tabulate
import pickle
from PIL import Image
import time
import os

# ---------- Load saved models ----------
mlp = build_mlp()
mlp.load_state_dict(torch.load("mlp.pth"))
mlp.eval()

cnn = build_cnn()
cnn.load_state_dict(torch.load("cnn.pth"))
cnn.eval()

snn = build_snn()
snn.load_state_dict(torch.load("snn.pth"))
snn.eval()

# Load saved training metrics
with open("metrics.pkl", "rb") as f:
    metrics = pickle.load(f)

# ---------- Transform ----------
transform = transforms.Compose([
    transforms.Grayscale(),
    transforms.Resize((28, 28)),
    transforms.ToTensor()
])

# ---------- Webcam ----------
cap = cv2.VideoCapture(0)
snapshot_interval = 5  # seconds
last_snapshot_time = time.time()
snapshot_count = 0

os.makedirs("snapshots", exist_ok=True)

print("\nPress 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    cv2.imshow("Webcam - Show a digit on paper", gray)

    current_time = time.time()
    if current_time - last_snapshot_time >= snapshot_interval:
        # Take snapshot
        snapshot_name = f"snapshots/snapshot_{snapshot_count}.jpg"
        cv2.imwrite(snapshot_name, gray)
        snapshot_count += 1
        last_snapshot_time = current_time

        # Convert NumPy array to PIL Image
        img = Image.fromarray(gray)
        img = transform(img).unsqueeze(0)  # (1,1,28,28)

        results = []
        for model_name, model in [("MLP", mlp), ("CNN", cnn), ("SNN", snn)]:
            start = time.time()
            with torch.no_grad():
                output = model(img)
                _, pred = torch.max(output, 1)
            end = time.time()

            # FLOPs for inference
            flops = FlopCountAnalysis(model, img).total()

            # Use previously saved training metrics
            train_acc = metrics[model_name]["accuracy"]
            energy = metrics[model_name]["energy_kWh"]

            results.append([
                model_name,
                pred.item(),
                f"{train_acc:.2f}%",
                f"{flops/1e6:.2f}M",
                f"{(end-start)*1000:.2f} ms",
                f"{energy:.6f} kWh"
            ])

        print(f"\n--- Snapshot taken at {time.strftime('%H:%M:%S')} ---")
        print(tabulate(results, headers=["Model", "Prediction", "Train Acc", "FLOPs", "Inference Time", "Energy (kWh)"]))

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()