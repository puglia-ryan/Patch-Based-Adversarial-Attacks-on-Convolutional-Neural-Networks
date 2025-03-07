import torch
import torchvision
import torchvision.transforms as transforms

#transforms for preprocessing (normalisation)
transform = transforms.Compost([transforms.ToTensor(), transforms.Normalize((0.5), (0-5))])

#Download MNIST dataset
train_dataset = torchvision.datasets.MNIST(root=".data", train=True, download=True, transform=transform)
test_dataset = torchvision.datasets.MNIST(root=".data", train=False, download=True, transform=transform)

