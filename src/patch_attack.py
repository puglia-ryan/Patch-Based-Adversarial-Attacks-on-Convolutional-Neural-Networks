import torch 
import torch.nn as nn
import numpy as np

def patch_attack(model, images, labels, epsilon, patch_size=(10, 10)):
    """Generates adversarial images by applying an attack to a small patch of an image
    
    Parameters:
    - model: The mnist model
    - images: Input images
    - labels: labels of the input images
    - epsilon: Perturbation strength
    - patch_size: Tuple (w, h) which defines the patch dimensions
    """
    model.eval()

    images = images.clone().detach().to(torch.float32)
    images.require_grad = True

    #forward pass of the model
    outputs = model(images)
    loss = nn.CrossEntropyLoss()(outputs, labels)


