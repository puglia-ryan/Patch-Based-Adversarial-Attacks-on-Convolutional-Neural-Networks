import torch
import torchvision
import torchvision.transforms as transforms
import torchvision.models as models
import torch.nn as nn
import torch.optim as optim
import os

#transforms for preprocessing (normalisation)
transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5), (0.5))])

#Download MNIST dataset
train_dataset = torchvision.datasets.MNIST(root="data", train=True, download=True, transform=transform)
test_dataset = torchvision.datasets.MNIST(root="data", train=False, download=True, transform=transform)

#Create the data loaders
train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=64, shuffle=True)
test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=64, shuffle=True)

#Import a pretrained model
model = models.resnet18()
#Input is changed to 1 channel (greyscalecle)
model.conv1 = nn.Conv2d(1, 64, kernel_size=3, stride=1, padding=1, bias=False)
model.fc = nn.Linear(model.fc.in_features, 10)  

# Move model to GPU if available
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

# Define loss function and optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

def train_model():
        # Train the model
    num_epochs = 5
    print("Training begin:")
    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        print(f"Epoch {epoch+1}/{num_epochs}, Loss: {running_loss/len(train_loader):.4f}")

    print("Training end")
    torch.save(model.state_dict(), "models/mnist_resnet18.pth")
    print("Model saved as models/mnist_resnet18.pth")

def evaluate_model():
    correct = 0
    total = 0
    class_correct = [0] * 10
    class_total = [0] * 10

    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            # Get the class with the highest probability
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

            for i in range(len(labels)):
                label = labels[i].item()
                class_correct[label] += (predicted[i] == label).item()
                class_total[label] += 1

        accuracy = 100 * correct / total

        print(f"Accuracy on test dataset: {accuracy:.2f}%")

        #Accuracies for each class (digits in mnist)
        for i in range(10):
            if class_total[i] > 0:
                print(f"Class {i}: {100 * class_correct[i] / class_total[i]: .2f}%")


if __name__ == "__main__":
    model_path = "models/mnist_resnet18.pth"
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=device))
    else:
        train_model()
        model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    evaluate_model()