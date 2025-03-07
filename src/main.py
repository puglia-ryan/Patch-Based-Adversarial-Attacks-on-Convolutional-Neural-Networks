import torch
import torchvision
import torchvision.transforms as transforms

#transforms for preprocessing (normalisation)
transform = transforms.Compost([transforms.ToTensor(), transforms.Normalize((0.5), (0-5))])

#Download MNIST dataset
train_dataset = torchvision.datasets.MNIST(root=".data", train=True, download=True, transform=transform)
test_dataset = torchvision.datasets.MNIST(root=".data", train=False, download=True, transform=transform)

#Create the data loaders
train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=64, shuffle=True)
test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=64, shuffle=True)