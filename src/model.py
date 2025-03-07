import torch
import torchvision.models as models
import torch.nn as nn
import os

def get_model(device):
    """Return a modified ResNet18 model for MNIST classification."""
    model = models.resnet18()
    model.conv1 = nn.Conv2d(1, 64, kernel_size=3, stride=1, padding=1, bias=False)  # Change input to 1 channel
    model.fc = nn.Linear(model.fc.in_features, 10)  # Change output layer to 10 classes
    model.to(device)
    return model

def load_model(model, model_path="models/mnist_resnet18.pth", device="cpu"):
    """Load the trained model weights if available."""
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=device))
        print(f"✅ Loaded model from {model_path}")
    else:
        print(f"❌ Model file not found: {model_path}")
    return model