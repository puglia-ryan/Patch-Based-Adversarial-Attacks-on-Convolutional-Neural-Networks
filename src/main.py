import torch
import os
from dataset import get_dataloaders
from model import get_model, load_model
from train import train_model
from evaluate import evaluate_model

if __name__ == "__main__":
    # Set up device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load dataset
    train_loader, test_loader = get_dataloaders()

    # Get model
    model = get_model(device)

    # Define model path
    model_path = "models/mnist_resnet18.pth"

    # Check if model exists, if not, train it
    if os.path.exists(model_path):
        model = load_model(model, model_path, device)
    else:
        train_model(model, train_loader, device, num_epochs=5, model_path=model_path)
        model = load_model(model, model_path, device)

    # Evaluate the model
    evaluate_model(model, test_loader, device)