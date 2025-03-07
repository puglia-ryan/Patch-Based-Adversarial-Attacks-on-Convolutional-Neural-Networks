Patch-Based Adversarial Attack on MNIST

This repository implements a patch-based adversarial attack on the MNIST dataset. The goal of this project is to explore how a small, localized patch perturbation can fool a neural network, even when the perturbation is applied only to a portion of the image. The project includes functionality to train a modified ResNet model on MNIST, evaluate its performance on both clean and adversarially perturbed images, and visualize the differences between clean and adversarial examples.
This project is part of my Bachelor Semester Project for Semester 6 of the BiCS at Uni.lu


Overview

    Dataset: MNIST (28×28 grayscale images of handwritten digits)
    Model: A modified ResNet18, adapted to accept single-channel input and output 10 classes
    Adversarial Attack: A patch-based variant of the Fast Gradient Sign Method (FGSM) that perturbs only a small region (patch) of the image rather than the entire image
    Evaluation: The model is evaluated on both clean images and adversarial images. Per-class and overall accuracies are computed.
    Visualization: A function is provided to display a clean image and its adversarial counterpart side by side for visual inspection of the attack's effect.


BSP6-MNIST-adversarial-attack-with-patches/
├── data/                      # Directory for MNIST dataset (downloaded automatically)
├── models/                    # Directory for saving trained model weights
├── src/                       # Source code
│   ├── dataset.py             # Functions to load and preprocess the MNIST dataset
│   ├── model.py               # Defines the modified ResNet model for MNIST
│   ├── train.py               # Contains the training loop for the model
│   ├── evaluate.py            # Evaluates model accuracy on clean and adversarial images
│   ├── patch_attack.py        # Implements the patch-based adversarial attack (FGSM-like)
│   ├── visualize.py           # Functions to visualize clean and adversarial examples side by side
│   └── main.py                # Main entry point for training, evaluation, and visualization
├── .gitignore                 # Git ignore file (excludes data and model weights)
└── README.md                  # This file
