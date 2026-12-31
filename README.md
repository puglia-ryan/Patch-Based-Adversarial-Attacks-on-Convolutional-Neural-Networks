# Patch-Based Adversarial Attacks on Convolutional Neural Networks

[![University](https://img.shields.io/badge/University-Luxembourg-blue)](https://www.uni.lu)
[![Project](https://img.shields.io/badge/Project-Bachelor%20Semester%20Project%20S6-informational)]()
[![Academic Year](https://img.shields.io/badge/Year-2024%2F25-lightgrey)]()

This repository implements and evaluates **universal patch-based adversarial attacks** against convolutional neural networks (CNNs) across three vision benchmarks of increasing complexity: **MNIST**, **CIFAR-10**, and **MS COCO2017**.

Rather than applying imperceptible noise across an entire image (as in classic FGSM/PGD attacks), this project optimizes a **single localized square patch** ("sticker") that generalizes across unseen test images and random placements to hijack model predictions. We systematically analyze the trade-off between **patch size (conspicuity)** and **attack potency**, identifying dataset-dependent saturation thresholds beyond which larger patches yield diminishing returns.

*Completed as part of the Bachelor Semester Project S6 (BiCS, Academic Year 2024/25) at the University of Luxembourg.*

---

## Table of Contents

- [Scientific Background](#scientific-background)
- [Attack Methodology](#attack-methodology)
- [Datasets & Models](#datasets--models)
- [Experimental Results](#experimental-results)
- [Code Architecture & Pipeline](#code-architecture--pipeline)
- [Getting Started](#getting-started)
- [Future Work](#future-work)
- [References](#references)
- [Author](#author)

---

## Scientific Background

Convolutional neural networks excel at visual recognition, but remain vulnerable to adversarial perturbations. Given a clean input *x* with true label *y* and a model *f*<sub>θ</sub>, a standard adversarial attack seeks a small perturbation δ bounded by an ℓ<sub>p</sub> norm such that:

> **min<sub>δ</sub> ||δ||<sub>p</sub>** &nbsp;&nbsp; s.t. &nbsp;&nbsp; **f<sub>θ</sub>(x + δ) ≠ y**

Common full-image attacks include:
- **FGSM (Fast Gradient Sign Method):** Single-step perturbation: x' = x + ε · sign(∇<sub>x</sub> L(θ, x, y)).
- **PGD (Projected Gradient Descent):** Iterative multi-step variant projecting back onto the ℓ<sub>p</sub> ball at each step.

**Patch-based adversarial attacks** take a different, more physically plausible approach: the perturbation is restricted to a fixed-size square region **P** ∈ ℝ<sup>k × k × C</sup> placed on top of the image. Because the patch is optimized over a distribution of images and random placements, it is **universal**—no per-image gradient computation is required at inference time.

---

## Attack Methodology

### Optimization Objective

Let ⊕<sub>u,v</sub> denote the overlay operator that places a trainable square patch **P** of size *k* at spatial coordinates *(u, v)* on an image *x*. During training, placements are sampled uniformly at random over valid locations *(u, v)* ~ *U*, and the patch is optimized across the data distribution *D* toward a target label y<sub>target</sub>:

> **max<sub>P</sub>** &nbsp; E<sub>(x,y) ~ D</sub> &nbsp; E<sub>(u,v) ~ U</sub> [ L( f<sub>θ</sub>(x ⊕<sub>u,v</sub> **P**), y<sub>target</sub> ) ]

> *Note:* See your implementation in `src/` for the exact loss sign convention used for targeted updates (minimizing cross-entropy on y<sub>target</sub> vs. maximizing the target-class objective).

### Training & Evaluation Pipeline

1. **Initialization:** Initialize the trainable patch **P** ∈ ℝ<sup>k × k × C</sup> with random noise.
2. **Random Overlay:** For each minibatch, overlay **P** at uniformly sampled coordinates *(u, v)* on each image.
3. **Iterative Optimization:** Update **P** with the **Adam** optimizer (learning rate α) for *T* iterations:

   > **P** ← **P** + α ∇<sub>P</sub> E<sub>(x,y),(u,v)</sub> [ L( f<sub>θ</sub>(x ⊕<sub>u,v</sub> **P**), y<sub>target</sub> ) ]

   Project **P** back into valid pixel bounds after every step.
4. **Evaluation:** Freeze **P**, apply it at random locations on unseen test images, and compute the evaluation metrics below.

### Evaluation Metrics

- **Attack Success Rate (ASR / Hit Rate):** Fraction of test images whose prediction is altered / forced to the target class after applying the patch.
- **Model Confidence:** Mean predicted probability assigned to the predicted (adversarial) class.
- **Model Accuracy:** Classification accuracy on adversarially patched images relative to the clean baseline *(not directly applicable as single-label accuracy for multi-object detection on MS COCO)*.
- **Size-Effect Analysis:** Evaluation of ASR as a function of absolute patch side length *k* and relative image area.

---

## Datasets & Models

| Dataset | Task | Image Specs | Model Architecture | Patch Sizes (k × k) | Target Class |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **MNIST** | Digit classification | 28×28 grayscale (60k / 10k split, `ToTensor()`) | 3-layer CNN (`Conv–ReLU–Pool × 2 + FC`) | `4, 8, 12, 16, 20, 24, 28` | `7` |
| **CIFAR-10** | Object classification | 32×32 RGB (50k / 10k split, normalized) | Pre-trained **ResNet-18** *(and Sequential CNN baseline)* | `4, 8, 12, 16, 20, 24, 28, 32` | `8` (`ship`) |
| **MS COCO2017** | Object detection (80 classes) | Resized so shorter side is 224 px | Pre-trained `fasterrcnn_resnet50_fpn` (`torchvision`) | `32, 64, 128, 256` | `Human/Person` |

---

## Experimental Results

### Quantitative Summary

| Dataset | Patch Size k | ASR / Hit Rate | Mean Confidence | Model Accuracy |
| :--- | :---: | :---: | :---: | :---: |
| **MNIST** | 4 | 0.124 | 0.681 | 0.876 |
| | 8 | 0.223 | 0.626 | 0.777 |
| | 12 | 0.381 | 0.580 | 0.619 |
| | 16 | 0.572 | 0.518 | 0.428 |
| | 20 | 0.796 | 0.503 | 0.204 |
| | 24 | 0.899 | 0.866 | 0.101 |
| | 28 | 0.901 | 0.999 | 0.099 |
| **CIFAR-10** | 4 | 0.055 | 0.743 | 0.683 |
| | 8 | 0.405 | 0.792 | 0.423 |
| | 12 | 0.822 | 0.923 | 0.192 |
| | 16 | 0.979 | 0.987 | 0.118 |
| | 20 | 0.998 | 0.999 | 0.107 |
| | 24 | 1.000 | 1.000 | 0.106 |
| | 28 | 1.000 | 1.000 | 0.106 |
| | 32 | 1.000 | 1.000 | 0.106 |
| **MS COCO2017** | 32 | 0.000 | 0.000 | — |
| | 64 | 0.040 | 0.134 | — |
| | 128 | 0.980 | 0.588 | — |
| | 256 | 1.000 | 0.940 | — |

### Key Findings

- **Conspicuity vs. Potency Trade-off:** Tiny patches remain relatively stealthy but achieve low ASR; larger patches reliably dominate predictions at the cost of visibility.
- **Saturation Thresholds:** Beyond a dataset-specific relative area, enlarging the patch produces negligible gains:
  - **MNIST:** ~**74%** of image area (saturation around `24×24`)
  - **CIFAR-10:** ~**25%** of image area (saturation around `16×16`)
  - **MS COCO2017:** ~**5%** of image area (sharp jump between `64×64` and `128×128`)
- **Dataset Complexity:** Simpler, low-variability images (MNIST, CIFAR-10) are fooled by small absolute patch sizes, yet require a larger *relative* coverage to override the object features. Complex scenes (MS COCO) require larger *absolute* patches, but they occupy only a small fraction of the overall frame once they overwhelm salient feature maps.
- **Universality:** A single optimized patch per dataset/size generalizes across unseen test images under random placements.

---

## Code Architecture & Pipeline

The codebase is built in **Python** using **PyTorch / torchvision** (and/or TensorFlow/Keras depending on the experiment script), **NumPy**, and **PIL**.

The pipeline is structured around four core stages:

1. **Data Loading & Preprocessing**
   - Loads MNIST, CIFAR-10, or the MS COCO2017 validation split.
   - Applies standard normalization and resizing (e.g., `ToTensor()` for MNIST; resizing shorter side to `224 px` for COCO).
2. **Model Loading & Training (`models/`)**
   - Checks whether pretrained or saved weights exist in `models/`.
   - For classification experiments, trains and saves the model if no checkpoint is found; for COCO2017, loads pretrained `fasterrcnn_resnet50_fpn` from `torchvision` in evaluation mode.
3. **Adversarial Patch Optimization**
   - Initializes a trainable patch tensor of shape `(C, k, k)` / `(k, k, C)`.
   - Applies the patch at random valid `(u, v)` coordinates per image in each minibatch.
   - Runs iterative Adam optimization with pixel-bound clamping/projection after each update.
4. **Evaluation & Visualization**
   - Evaluates the fixed patch over test images across configured patch sizes *k*.
   - Computes ASR / Hit Rate, mean confidence, and model accuracy.
   - Visualizes metric curves vs. patch size and displays side-by-side clean/patched examples with predicted labels, bounding boxes (COCO), and confidence scores.

---

## Getting Started

### 1. Clone the Repository

```bash
git clone <your-repo-url>
cd <your-repo-directory>
```

### 2. Set Up the Environment

Create and activate the Conda environment from `bsp6_v1.yml`:

```bash
conda env create -f bsp6_v1.yml
conda activate <env-name>
```

### 3. Run Experiments

Run the main entry point:

```bash
python src/main.py
```

The script checks `models/` for saved weights (training and saving the model if missing), optimizes the adversarial patch(es), evaluates performance on clean vs. patched images, and displays/saves visualizations.

> **Configuration:** You can adjust hyperparameters such as **patch size (k)**, **target class**, **learning rate (α)**, **number of iterations (T)**, and (if using the FGSM baseline) **epsilon (ε)** directly in the script configuration.
> *(If your repository uses separate scripts or CLI flags for MNIST, CIFAR-10, and MS COCO2017, list them here.)*

---

## Future Work

- **Physical-World Evaluation:** Print optimized patches and evaluate robustness against real cameras, live video feeds, lighting changes, reflections, rotations, and perspective warps.
- **Defenses & Mitigation:** Explore patch detection, localization, and inpainting methods to neutralize adversarial patches before inference.
- **Cross-Model Transferability:** Test whether patches crafted on one architecture transfer to others (e.g., ResNet → VGG, object detectors → image classifiers).

---

## References

1. T. B. Brown, D. Mané, A. Roy, M. Abadi, and J. Gilmer (2017). *Adversarial Patch*. `arXiv:1712.09665`.
2. A. Rosebrock (2020). *Targeted Adversarial Attacks with Keras and TensorFlow*. PyImageSearch.
3. TensorFlow Authors (2024). *Adversarial Example Using FGSM*. TensorFlow Tutorials.
4. University of Amsterdam DLC Team (2025). *Adversarial Attacks Tutorial*. UvA Deep Learning Course.

---

## Author

**Ryan Puglia**
Bachelor in Computer Science (BiCS), University of Luxembourg
Belval, Luxembourg
Email: `ryan.puglia.001@student.uni.lu`

If you reference this project, please cite:

```bibtex
@misc{puglia2025patch,
  author = {Puglia, Ryan},
  title  = {Patch-Based Adversarial Attacks on Convolutional Neural Networks},
  year   = {2025},
  note   = {Bachelor Semester Project S6, University of Luxembourg}
}
```
