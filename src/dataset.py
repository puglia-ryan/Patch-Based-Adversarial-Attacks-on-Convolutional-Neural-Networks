import torchvision
import torchvision.transforms as transforms
import torch

def get_dataloaders(batch_size=64):
    """Load MNIST dataset and return train & test DataLoaders."""
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))  # Fixed normalization syntax
    ])

    train_dataset = torchvision.datasets.MNIST(root="data", train=True, download=True, transform=transform)
    test_dataset = torchvision.datasets.MNIST(root="data", train=False, download=True, transform=transform)

    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, test_loader
