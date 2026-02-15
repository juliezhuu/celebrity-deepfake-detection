"""
Model definitions and utilities for the deepfake detection pipeline.

Includes the custom MLP classification head and model loading functions
for the Vision Transformer (ViT) backbone.
"""

import torch
import torch.nn as nn
from transformers import ViTForImageClassification, ViTImageProcessor


# Default label mappings
ID2LABEL = {0: "real", 1: "fake"}
LABEL2ID = {"real": 0, "fake": 1}

# Default pretrained model
DEFAULT_MODEL_NAME = "prithivMLmods/Deep-Fake-Detector-v2-Model"


class MLPHead(nn.Module):
    """
    Custom Multi-Layer Perceptron classification head for the Vision Transformer.

    Replaces the default single-linear-layer classifier with a deeper head
    that includes a hidden layer, ReLU activation, and dropout for regularization.

    Args:
        in_features: Dimensionality of the ViT's [CLS] token output (typically 768).
        hidden_dim: Number of neurons in the hidden layer.
        num_labels: Number of output classes (2 for real/fake).
        dropout: Dropout probability for regularization.
    """

    def __init__(self, in_features: int, hidden_dim: int = 512,
                 num_labels: int = 2, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_labels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def build_model(
    model_name: str = DEFAULT_MODEL_NAME,
    hidden_dim: int = 512,
    dropout: float = 0.1,
    freeze_backbone: bool = True,
    device: torch.device | None = None,
) -> tuple[ViTForImageClassification, ViTImageProcessor]:
    """
    Build the ViT model with a custom MLP classification head.

    Args:
        model_name: HuggingFace model identifier.
        hidden_dim: Hidden dimension for the MLP head.
        dropout: Dropout rate for the MLP head.
        freeze_backbone: Whether to freeze the ViT backbone weights.
        device: Target device (auto-detected if None).

    Returns:
        Tuple of (model, processor).
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = ViTForImageClassification.from_pretrained(
        model_name,
        num_labels=2,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
        ignore_mismatched_sizes=True,
    )

    processor = ViTImageProcessor.from_pretrained(model_name)

    # Freeze backbone
    if freeze_backbone:
        for p in model.vit.parameters():
            p.requires_grad = False

    # Replace classifier with custom MLP head
    in_features = model.classifier.in_features
    model.classifier = MLPHead(
        in_features=in_features,
        hidden_dim=hidden_dim,
        num_labels=2,
        dropout=dropout,
    )

    # Keep config consistent
    model.config.num_labels = 2
    model.config.id2label = ID2LABEL
    model.config.label2id = LABEL2ID

    model.to(device)
    return model, processor


def load_trained_model(
    checkpoint_path: str,
    model_name: str = DEFAULT_MODEL_NAME,
    device: torch.device | None = None,
) -> tuple[ViTForImageClassification, ViTImageProcessor]:
    """
    Load a trained model from a checkpoint file.

    Handles `torch.compile` state dict key prefixes automatically.

    Args:
        checkpoint_path: Path to the saved .pt checkpoint.
        model_name: HuggingFace model identifier used during training.
        device: Target device (auto-detected if None).

    Returns:
        Tuple of (model, processor).
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model, processor = build_model(model_name=model_name, device=device)

    checkpoint = torch.load(checkpoint_path, map_location=device)
    state_dict = checkpoint["model_state_dict"]

    # Strip torch.compile prefixes if present
    clean_state_dict = {}
    for k, v in state_dict.items():
        new_k = k.removeprefix("_orig_mod.")
        clean_state_dict[new_k] = v

    model.load_state_dict(clean_state_dict, strict=False)
    model.eval()

    print(f"✅ Model loaded from: {checkpoint_path}")
    print(f"   Checkpoint val accuracy: {checkpoint.get('val_acc', 'N/A')}")

    return model, processor


def count_parameters(model: nn.Module) -> dict:
    """
    Count total and trainable parameters in a model.

    Returns:
        Dictionary with 'total', 'trainable', and 'frozen' parameter counts.
    """
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        "total": total,
        "trainable": trainable,
        "frozen": total - trainable,
    }
