import torch 
import torch.nn as nn
import numpy as np

def patch_attack(model, images, labels, epsilon, patch_size=(10, 10), device=None):
    """Generates adversarial images by applying an attack to a small patch of an image
    
    Parameters:
    - model: The mnist model
    - images: Input images
    - labels: labels of the input images
    - epsilon: Perturbation strength
    - patch_size: Tuple (w, h) which defines the patch dimensions
    """
    model.eval()

    if device is None:
        device = next(model.parameters()).device

    images = images.clone().detach().float().to(device)
    images.requires_grad = True

    #forward pass of the model
    outputs = model(images)
    loss = nn.CrossEntropyLoss()(outputs, labels)

    #gradient of loss
    model.zero_grad()
    loss.backward()

    #gradient sign
    sign_gradient = images.grad.sign()

    #the adversarial images are then created
    adversarial_images = images.clone().detach()

    batch_size, _, img_h, img_w = images.shape
    patch_h, patch_w = patch_size

    for i in range(batch_size):
        #patch's top left corner is randomly selected for now
        x = np.random.randint(0, img_w - patch_w)
        y = np.random.randint(0, img_h - patch_h)

        #The perturbation is applied in the selected patch
        adversarial_images[i, :, y:y+patch_h, x:x+patch_w] += epsilon * sign_gradient[i, :, y:y+patch_h, x:x+patch_w]
    
    adversarial_images = torch.clamp(adversarial_images, -1, 1)

    return adversarial_images
