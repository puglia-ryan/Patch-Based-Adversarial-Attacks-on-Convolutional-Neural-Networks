# Patch-Based Adversarial Attack on MNIST

This repository implements a patch-based adversarial attack on the MNIST dataset. The goal of this project is to explore how a small, localized patch perturbation can fool a neural network, even when the perturbation is applied only to a portion of the image. The project includes functionality to train a modified ResNet model on MNIST, evaluate its performance on both clean and adversarially perturbed images, and visualize the differences between clean and adversarial examples.
This project is part of my Bachelor Semester Project for Semester 6 of the BiCS at Uni.lu


## Overview

    Dataset: MNIST (28×28 grayscale images of handwritten digits)
    Model: A modified ResNet18, adapted to accept single-channel input and output 10 classes
    Adversarial Attack: A patch-based variant of the Fast Gradient Sign Method (FGSM) that perturbs only a small region (patch) of the image rather than the entire image
    Evaluation: The model is evaluated on both clean images and adversarial images. Per-class and overall accuracies are computed.
    Visualization: A function is provided to display a clean image and its adversarial counterpart side by side for visual inspection of the attack's effect.

## How to Run

    1. Setup Environment:
        Create a Conda environment using the bsp6_v1.yml file using the following command:
        conda env create -f bsp6_v1.yml

    2. Training the Model:
        Run python src/main.py.
        The script checks if a trained model exists in the models/ directory. If not, it trains the model on the MNIST dataset and saves the weights.
        You can alter the epsilon value and the patch size to your liking

    3. Evaluation & Visualization:
        The same script evaluates the model on clean images and on images with adversarial patches.
        It computes overall and per-class accuracies for both clean and adversarial examples.
        Additionally, a random clean image and its adversarial counterpart are displayed side by side for visual comparison.
