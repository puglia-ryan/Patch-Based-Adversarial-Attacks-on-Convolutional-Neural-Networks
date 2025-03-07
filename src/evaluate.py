import torch
from patch_attack import patch_attack

def evaluate_model(model, test_loader, device, epsilon, patch_size):
    """Evaluate the model on the test dataset."""
    model.eval()
    correct_clean = 0
    total = 0
    class_correct = [0] * 10
    class_total = [0] * 10

    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)

            #predictions on the unaltered images
            outputs_clean = model(images)
            _, predicted_clean = torch.max(outputs_clean, 1)
            correct_clean += (predicted_clean == labels).sum().item()

            total += labels.size(0)

            for i in range(len(labels)):
                label = labels[i].item()
                class_correct[label] += (predicted_clean[i] == label).item()
                class_total[label] += 1

    accuracy_clean = 100 * correct_clean / total
    print(f"Accuracy on clean images: {accuracy_clean:.2f}%")
    for i in range(10):
        if class_total[i] > 0:
            print(f"Class {i}: {100 * class_correct[i] / class_total[i]:.2f}%")

    correct_adv = 0
    class_correct_adv = [0] * 10
    class_total_adv = [0] * 10

    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)
        #Generate the adversarial images
        adversarial_images = patch_attack(model, images, labels, epsilon, patch_size, device=device)

        #predictions on the adversarial images
        outputs_adv = model(adversarial_images)
        _, predicted_adv = torch.max(outputs_adv, 1)
        correct_adv += (predicted_adv == labels).sum().item()

        for i in range(len(labels)):
            label = labels[i].item()
            class_correct_adv[label] += (predicted_adv[i] == label).item()
            class_total_adv[label] += 1

    accuracy_adv = 100 * correct_adv / total
    print(f"Accuracy of adversarial images: {accuracy_adv:.24}%")
    for i in range(10):
        if class_total_adv[i] > 0:
            print(f"Class {i}: {100 * class_correct_adv[i] / class_total_adv[i]:.2f}%")