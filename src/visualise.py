import torch
import matplotlib.pyplot as plt
from patch_attack import patch_attack
import random

def display_clean_and_adv(model, images, labels, epsilon, patch_size, device):
    "Displays a clean and adversarial version of the same image"
    
    images = images.to(device)
    labels = labels.to(device)

    adversarial_images = patch_attack(model, images, labels, epsilon, patch_size, device)

    #A random index is chosen for the image to be displayed
    idx = random.randint(0, images.size(0) - 1)

    clean_image = images[idx].detach().cpu()
    adv_image = adversarial_images[idx].detach().cpu()

    #Unnormalise the images
    clean_image = clean_image * 0.5 + 0.5
    adv_image = adv_image * 0.5 + 0.5

    #Convert tensors to numpy arrays
    clean_image_np = clean_image.squeeze().numpy()
    adv_image_np = adv_image.squeeze().numpy()

    # Plot the images side by side
    fig, axes = plt.subplots(1, 2, figsize=(8, 4))
    axes[0].imshow(clean_image_np, cmap='gray')
    axes[0].set_title("Clean Image")
    axes[0].axis("off")
    
    axes[1].imshow(adv_image_np, cmap='gray')
    axes[1].set_title("Adversarial Image")
    axes[1].axis("off")
    
    plt.tight_layout()
    plt.show()