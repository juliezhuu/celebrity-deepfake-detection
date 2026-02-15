<div align="center">

# 🔍 Celebrity Deepfake Detection

### Transfer Learning & Explainability for Realistic Face Manipulations

[![Python](https://img.shields.io/badge/Python-3.9+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org)
[![Hugging Face](https://img.shields.io/badge/HuggingFace-Transformers-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)](https://huggingface.co)
[![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)](LICENSE)

*A deep learning pipeline for detecting celebrity deepfakes using a fine-tuned Vision Transformer (ViT), with Grad-CAM and Attention Rollout for model interpretability.*

[Overview](#-overview) · [Results](#-results) · [Architecture](#-architecture) · [Getting Started](#-getting-started) · [Notebooks](#-notebooks) · [Explainability](#-explainability)

---

<img src="assets/pipeline_overview.png" alt="Pipeline Overview" width="800"/>

</div>

## 📋 Overview

Recent advances in generative models have made deepfake images increasingly realistic and accessible. While these technologies enable creative applications, they also pose serious societal risks—including misinformation, identity misuse, and reputational harm—particularly for public figures whose images are widely available online.

This project investigates **celebrity deepfake image detection** using a **transfer learning–based deep learning model**. Rather than training a detector from scratch, we fine-tune a pretrained Vision Transformer and evaluate its ability to distinguish real and fake celebrity images across realistic datasets. Beyond accuracy, we emphasize **interpretability**, aiming to understand what visual cues the model relies on when making predictions.

### Key Highlights

- 🧠 **Transfer Learning** — Fine-tuned pretrained [Deep-Fake-Detector-v2](https://huggingface.co/prithivMLmods/Deep-Fake-Detector-v2-Model) ViT model
- 🎯 **76.4% Accuracy** on the challenging Celeb-DF v2 benchmark
- 🔬 **Explainability** — Grad-CAM & Attention Rollout visualizations reveal what the model "sees"
- ⚡ **Efficient Training** — Frozen backbone + custom MLP head with only ~395K trainable parameters
- 📊 **Comprehensive Evaluation** — ROC curves, PR curves, confusion matrices, and per-class metrics

## 🚀 Results

### Performance Metrics

| Metric | Score |
|--------|-------|
| **Overall Accuracy** | 76.37% |
| **ROC AUC** | 0.84 |
| **Real Precision** | 97.16% |
| **Real Recall** | 76.13% |
| **Fake Precision** | 25.59% |
| **Fake Recall** | 78.68% |
| **Fake F1 Score** | 38.61% |

> **Note:** The model was evaluated on the highly challenging Celeb-DF v2 dataset, which was specifically designed to eliminate obvious artifacts present in earlier deepfake benchmarks.

### Training Curves & Evaluation Visualizations

<div align="center">
<img src="assets/training_results.png" alt="Training Results" width="850"/>
</div>

*Training and validation loss/accuracy curves, confusion matrices, ROC curve, precision-recall curve, prediction distributions, and metrics summary.*

### Explainability Visualizations

<div align="center">
<img src="assets/attention_rollout.png" alt="Attention Rollout" width="700"/>
</div>

*Attention rollout visualization comparing real vs. fake predictions. Warmer regions indicate stronger influence on the model's decision.*

## 🏗 Architecture

### Model Pipeline

```
Video Frames → Resize (224×224) → Normalize (ImageNet) → ViT Backbone (Frozen) → MLP Head → Real/Fake
```

### Vision Transformer Setup

| Component | Details |
|-----------|---------|
| **Base Model** | `prithivMLmods/Deep-Fake-Detector-v2-Model` |
| **Backbone** | ViT (Vision Transformer) — Frozen |
| **Classifier** | Custom MLP Head (768 → 512 → 2) |
| **Activation** | ReLU + Dropout (0.1) |
| **Total Parameters** | ~86M |
| **Trainable Parameters** | ~395K |

### Training Configuration

| Hyperparameter | Value |
|----------------|-------|
| Optimizer | AdamW |
| Learning Rate | 1e-4 |
| Weight Decay | 1e-4 |
| Scheduler | Cosine Annealing |
| Batch Size | 256 |
| Max Epochs | 20 |
| Early Stopping | Patience = 3 |
| Mixed Precision | FP16 (AMP) |

## 📂 Project Structure

```
celebrity-deepfake-detection/
├── README.md
├── requirements.txt
├── LICENSE
│
├── Notebooks/
│   ├── 01_data_preprocessing.ipynb    # Frame extraction, transforms, data splits
│   ├── 02_model_training.ipynb        # ViT loading, fine-tuning, training loop
│   ├── 03_evaluation.ipynb            # Metrics, confusion matrices, ROC/PR curves
│   └── 04_explainability.ipynb        # Grad-CAM & Attention Rollout analysis
│
├── src/
│   ├── __init__.py
│   ├── model.py                       # MLPHead & model loading utilities
│   ├── data.py                        # Dataset & DataLoader utilities
│   ├── train.py                       # Training & evaluation functions
│   └── explainability.py              # Grad-CAM & Attention Rollout
│
├── assets/                            # Diagrams, visualizations, result images
│
└── data/
    └── celeb-df-v2/                   # Dataset (not tracked by git)
        └── frames/
            ├── real/
            └── fake/
```

## 🛠 Getting Started

### Prerequisites

- Python 3.9+
- CUDA-compatible GPU (recommended)
- ~10 GB disk space for dataset

### Installation

```bash
# Clone the repository
git clone https://github.com/juliezhuu/celebrity-deepfake-detection.git
cd celebrity-deepfake-detection

# Create a virtual environment
python -m venv venv
source venv/bin/activate  # On macOS/Linux

# Install dependencies
pip install -r requirements.txt
```

### Dataset Setup

1. Download the [Celeb-DF v2 dataset](https://www.kaggle.com/datasets/reubensuju/celeb-df-v2/data)
2. Place videos in `data/celeb-df-v2/videos/real/` and `data/celeb-df-v2/videos/fake/`
3. Run the preprocessing notebook to extract frames:

```bash
jupyter notebook Notebooks/01_data_preprocessing.ipynb
```

### Quick Start

```python
from src.model import load_trained_model
from src.explainability import ViTGradCAM, get_attention_rollout

# Load the fine-tuned model
model, processor = load_trained_model("path/to/checkpoint.pt")

# Run inference
prediction = model(pixel_values=image_tensor)
label = prediction.logits.argmax(dim=1)  # 0 = real, 1 = fake
```

## 📓 Notebooks

| Notebook | Description |
|----------|-------------|
| [`01_data_preprocessing.ipynb`](Notebooks/01_data_preprocessing.ipynb) | Video frame extraction with OpenCV, image transforms, balanced subset sampling, stratified train/val/test splits (80/10/10) |
| [`02_model_training.ipynb`](Notebooks/02_model_training.ipynb) | Pretrained ViT loading, backbone freezing, custom MLP head, training loop with mixed precision, early stopping, and checkpoint saving |
| [`03_evaluation.ipynb`](Notebooks/03_evaluation.ipynb) | Comprehensive metrics (accuracy, precision, recall, F1, ROC AUC, PR AUC), confusion matrices, ROC/PR curves, prediction distributions |
| [`04_explainability.ipynb`](Notebooks/04_explainability.ipynb) | Grad-CAM and Attention Rollout visualizations, real vs. fake comparative analysis, heatmap overlays |

## 🔬 Explainability

Understanding *why* a deepfake detector makes its decisions is essential for both trust and forensic reliability. We apply two attention-based visualization techniques:

### Grad-CAM (Gradient-weighted Class Activation Mapping)

Grad-CAM uses gradients flowing into the final transformer layer to produce a coarse localization map highlighting the important regions in the image for prediction.

```python
gradcam = ViTGradCAM(model)
original, overlay, prediction, true_label = run_gradcam_on_dataset_index(dataset, idx, gradcam)
```

### Attention Rollout

Attention Rollout recursively combines attention weights across all transformer layers to trace how information flows from input patches to the final classification token.

```python
rollout = get_attention_rollout(model, pixel_values)
heatmap = generate_rollout_heatmap(rollout)
```

### Key Findings

- ✅ The model attends to **meaningful facial regions** (eyes, nose, mouth boundaries)
- ✅ It largely avoids relying on **irrelevant background features**
- ⚠️ Misclassifications often correspond to **diffuse or noisy attention patterns**
- 🔍 Fake images tend to show **different attention distributions** around facial boundaries compared to real images

## 📊 Dataset

### Celeb-DF v2

| Property | Details |
|----------|---------|
| **Source** | [Kaggle - Celeb-DF v2](https://www.kaggle.com/datasets/reubensuju/celeb-df-v2/data) |
| **Content** | Real & manipulated celebrity facial videos |
| **Challenge** | High-quality face-swaps with minimal visual artifacts |
| **Frame Extraction** | 30 uniformly sampled frames per video |
| **Image Size** | 224 × 224 (resized) |
| **Normalization** | ImageNet mean & std |
| **Balanced Subset** | 5,000 frames (2,500 per class) |
| **Split** | 80% train / 10% val / 10% test (stratified) |

## 📚 References

- Kumar, P., Kumar, M. K., & Sharma, H. K. (2023). *A GAN-Based Model of Deepfake Detection in Social Media.* Procedia Computer Science.
- Nirkin, Y., Keller, Y., & Hassner, T. (2020). *DeepFake Detection Based on the Discrepancy Between the Face and its Context.*
- Li, Y., Yang, X., Sun, P., Qi, H., & Lyu, S. (2020). *Celeb-DF: A Large-Scale Challenging Dataset for DeepFake Forensics.*
- Dosovitskiy, A., et al. (2021). *An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale.* ICLR.

## 👥 Team

| Name | Contribution |
|------|-------------|
| **Chris Breton** | Data acquisition & preprocessing, frame extraction pipeline |
| **Sarvesh Miskin** | Transfer learning model setup, ViT configuration, MLP head |
| **Keenan J Hui** | Hyperparameter tuning, evaluation metrics, visualization |
| **Julian Lu** | Explainability analysis, Grad-CAM, Attention Rollout |
| **Julie Zhu** | Problem framing, literature review, report integration, project coordination |

*Completed as part of the Advanced Machine Learning course (MSBA Program) under the guidance of Dr. Joydeep Ghosh.*

## 📄 License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

---

<div align="center">

**[📖 Read the Full Article on Medium](https://medium.com/@juliezhu)** · **[🔗 View on GitHub](https://github.com/juliezhuu/celebrity-deepfake-detection)**

</div>