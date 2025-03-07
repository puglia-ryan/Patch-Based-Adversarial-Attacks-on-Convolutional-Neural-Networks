import torch
import os
from dataset import get_dataloaders
from model import get_model, load_model
from train import train_model
from evaluate import evaluate_model
from visualise import display_clean_and_adv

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

    epsilon = 0.5
    patch_size = (10, 10)
    # Evaluate the model
    evaluate_model(model, test_loader, device, epsilon, patch_size)

     # Visualize an example (using the first batch from the test loader)
    images, labels = next(iter(test_loader))
    display_clean_and_adv(model, images, labels, epsilon=0.2, patch_size=(7, 7), device=device)