# data_loader.py
import torch
from torchvision.datasets import MNIST
from torch.utils.data import DataLoader
import torchvision.transforms as transforms

# Transform to normalize and convert images to tensors
transform = transforms.Compose([
    transforms.Grayscale(),   # just in case
    transforms.Resize((28, 28)),
    transforms.ToTensor()
])

# Download MNIST dataset
train_dataset = MNIST(root='./data', train=True, download=True, transform=transform)
test_dataset = MNIST(root='./data', train=False, download=True, transform=transform)

# Create DataLoaders
train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)
