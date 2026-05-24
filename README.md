# OncoVision-AI: Lung & Colon Cancer Classification

[![PyTorch](https://img.shields.io/badge/PyTorch-2.7.1-EE4C2C.svg?style=flat-square&logo=pytorch)](https://pytorch.org/)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB.svg?style=flat-square&logo=python)](https://www.python.org/)
[![Dataset: LC25000](https://img.shields.io/badge/Dataset-LC25000-blue.svg?style=flat-square)](https://arxiv.org/abs/1912.12142)

A high-performance deep learning pipeline designed to automatically classify histopathological images of lung and colon tissues. Using a transfer learning approach with an EfficientNet-B0 backbone, this model achieves **~99% test accuracy** across 5 distinct clinical categories.

## 📌 Project Overview

Pathological examination of tissue slides is the gold standard for cancer diagnosis, but it is time-consuming and subject to human fatigue. **OncoVision-AI** serves as a proof-of-concept for an automated secondary-screening tool, capable of distinguishing between benign tissues, adenocarcinomas, and squamous cell carcinomas with high confidence and minimal latency.

### The 5 Clinical Classes
*   **Colon Adenocarcinoma** (Malignant)
*   **Benign Colon Tissue** (Healthy)
*   **Lung Adenocarcinoma** (Malignant)
*   **Lung Squamous Cell Carcinoma** (Malignant)
*   **Benign Lung Tissue** (Healthy)

## 🔬 Model Architecture & Strategy

*   **Backbone**: `EfficientNet-B0` (Pretrained on ImageNet). Chosen for its optimal balance of parameters (5.3M) and state-of-the-art feature extraction capabilities.
*   **Training Strategy**: Two-phase transfer learning.
    1.  **Feature Extraction**: Training a custom classification head while the backbone remains frozen.
    2.  **Fine-Tuning**: Unfreezing the entire network with a significantly reduced learning rate (`1e-4`) to adapt low-level features to histopathology imagery.
*   **Optimization**: AdamW optimizer coupled with Cosine Annealing learning rate scheduling.
*   **Regularization**: Label smoothing (0.1), Dropout (p=0.3), and L2 Weight Decay to prevent overconfidence and overfitting.

## 📊 Performance Metrics

The model was evaluated on a strict hold-out test set (15% of the total 25,000 images), yielding exceptional results:

*   **Overall Accuracy**: ~99.0%
*   **Inference Latency**: <1s per image (GPU accelerated)

*(Detailed classification reports, confusion matrices, and training history plots are automatically generated in the `outputs/` directory upon training completion).*

## 🚀 Quick Start Guide

### Prerequisites
*   Windows 10/11
*   NVIDIA GPU (4GB+ VRAM recommended)
*   Python 3.12

### Installation

1.  Clone the repository:
    ```bash
    git clone https://github.com/Netrajyoti-gith/OncoVision-AI.git
    cd OncoVision-AI
    ```

2.  Run the automated setup script to configure the isolated environment and dependencies:
    ```cmd
    setup.bat
    ```

### Training

To initiate the full training pipeline (automatically downloads the LC25000 dataset via Kaggle API):

```cmd
run_training.bat
```
*Note: Ensure you have your `kaggle.json` configured in your `~/.kaggle` directory prior to running.*

### Inference

To classify a new histopathological image using the best saved model:

```cmd
venv\Scripts\activate
python predict.py --image path/to/your/image.jpeg
```

## 🛠️ Project Structure

```text
├── train.py           # Core training pipeline, data loading, and evaluation
├── predict.py         # Inference script for classifying unseen images
├── setup.bat          # Environment provisioning script
├── run_training.bat   # Automated training execution wrapper
├── requirements.txt   # Python dependency specifications
└── README.md          # Project documentation
```

## ⚖️ License
This project is open-source and available under the MIT License. The LC25000 dataset is governed by its respective authors and Kaggle's terms of use.

---
*Developed as a high-precision medical imaging classification prototype.*
