import torch
import matplotlib.pyplot as plt
from patch_attack import patch_attack

def display_clean_and_adv(model, images, labels, epsilon, patch_size, device):
    "Displays a clean and adversarial version of the same image"

    return