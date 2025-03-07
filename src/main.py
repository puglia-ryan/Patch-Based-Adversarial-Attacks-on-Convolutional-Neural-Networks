import torch
import torchvision
import torchvision.transforms as transforms
import torchvision.models as models
import torch.nn as nn

#transforms for preprocessing (normalisation)
transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5), (0-5))])

#Download MNIST dataset
train_dataset = torchvision.datasets.MNIST(root=".data", train=True, download=True, transform=transform)
test_dataset = torchvision.datasets.MNIST(root=".data", train=False, download=True, transform=transform)

#Create the data loaders
train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=64, shuffle=True)
test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=64, shuffle=True)

#Import a pretrained model
model = models.resnet18(pretrained=True)
#Input is changed to 1 channel (greyscalecle)
model.conv1 = nn.Conv2d(1, 64, kernel_size=3, stride=1, padding=1, bias=False)
model.fc = nn.Linear(model.fc.in_features, 10)  