"""
Explainability and interpretability utilities for the deepfake detection model.

Implements Grad-CAM and Attention Rollout for Vision Transformers to
visualize which image regions influence the model's predictions.
"""


import numpy as np
import cv2
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import torch
import torch.nn as nn


class ViTGradCAM:
    """
    Gradient-weighted Class Activation Mapping (Grad-CAM) for Vision Transformers.

    Uses gradients flowing into the classifier head combined with the final
    hidden states to produce a coarse localization map highlighting important
    image regions.

    Args:
        model: A ViTForImageClassification model.
    """

    def __init__(self, model: nn.Module):
        self.model = model
        self.model.eval()
        self.gradients = None

        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0]

        model.classifier.register_backward_hook(backward_hook)

    def generate_cam(self, hidden_states: torch.Tensor, class_idx: int) -> torch.Tensor:
        """
        Generate Class Activation Map from hidden states and gradients.

        Args:
            hidden_states: Final layer hidden states (B, tokens, hidden_dim).
            class_idx: Target class index for CAM generation.

        Returns:
            CAM tensor (B, num_patches) normalized to [0, 1].
        """
        grads = self.gradients[:, class_idx].unsqueeze(-1).unsqueeze(-1)
        cam = (hidden_states * grads).sum(dim=-1)
        cam = cam[:, 1:]  # Remove CLS token
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-6)
        return cam


def overlay_heatmap(
    image: np.ndarray,
    cam: np.ndarray,
    alpha: float = 0.4,
) -> np.ndarray:
    """
    Overlay a heatmap on an original image.

    Args:
        image: Original image as (H, W, 3) uint8 array.
        cam: Activation map in [0, 1] (e.g., 14×14 for ViT).
        alpha: Blending factor for the heatmap overlay.

    Returns:
        Overlaid image as (H, W, 3) uint8 array.
    """
    cam_resized = cv2.resize(cam, (image.shape[1], image.shape[0]))
    heatmap = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    return cv2.addWeighted(image, 1 - alpha, heatmap, alpha, 0)


def unnormalize_image(tensor: torch.Tensor) -> np.ndarray:
    """
    Convert a normalized image tensor back to a displayable uint8 array.

    Args:
        tensor: Image tensor (C, H, W) normalized with ImageNet stats.

    Returns:
        Image as (H, W, 3) uint8 numpy array.
    """
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    img = tensor.permute(1, 2, 0).cpu().numpy()
    img = img * std + mean
    return (np.clip(img, 0, 1) * 255).astype(np.uint8)


def run_gradcam(
    model: nn.Module,
    gradcam: ViTGradCAM,
    dataset,
    index: int,
    device: torch.device,
    id2label: dict | None = None,
) -> tuple[np.ndarray, np.ndarray, int, int]:
    """
    Run Grad-CAM on a single dataset sample.

    Args:
        model: The ViT model.
        gradcam: ViTGradCAM instance.
        dataset: The image dataset.
        index: Sample index in the dataset.
        device: Target device.
        id2label: Optional label mapping for display.

    Returns:
        Tuple of (original_image, overlay_image, predicted_class, true_label).
    """
    img_tensor, label = dataset[index]
    img_input = img_tensor.unsqueeze(0).to(device)

    outputs = model(pixel_values=img_input, output_hidden_states=True)
    logits = outputs.logits
    hidden_states = outputs.hidden_states[-1]

    pred_class = logits.argmax(dim=1).item()

    model.zero_grad()
    logits[0, pred_class].backward()

    cam_flat = gradcam.generate_cam(hidden_states, pred_class)[0]
    cam = cam_flat.reshape(14, 14).detach().cpu().numpy()
    cam = np.maximum(cam, 0)
    cam = cam / (cam.max() + 1e-6)

    orig = unnormalize_image(img_tensor)
    overlay = overlay_heatmap(orig, cam)

    return orig, overlay, pred_class, label


def get_attention_rollout(
    model: nn.Module,
    pixel_values: torch.Tensor,
    discard_ratio: float = 0.0,
) -> torch.Tensor:
    """
    Compute attention rollout for a HuggingFace ViT model.

    Recursively multiplies attention matrices across layers to trace how
    information flows from input patches to the classification token.

    Args:
        model: ViT model (must support output_attentions=True).
        pixel_values: Input image tensor (B, C, H, W).
        discard_ratio: Fraction of lowest attention weights to zero out.

    Returns:
        Rollout attention tensor (B, tokens, tokens).
    """
    outputs = model(pixel_values=pixel_values, output_attentions=True)
    attentions = outputs.attentions

    # Average across attention heads
    attn_avg = [att.mean(dim=1) for att in attentions]

    rollout = attn_avg[0]
    for i in range(1, len(attn_avg)):
        attn = attn_avg[i]

        if discard_ratio > 0:
            flat = attn.reshape(attn.shape[0], -1)
            threshold = flat.quantile(discard_ratio, dim=1).unsqueeze(1).unsqueeze(1)
            attn = torch.where(attn < threshold, torch.zeros_like(attn), attn)

        attn = attn / attn.sum(dim=-1, keepdim=True)
        rollout = attn @ rollout

    return rollout


def generate_rollout_heatmap(
    rollout: torch.Tensor,
    image_shape: tuple[int, int] = (224, 224),
) -> np.ndarray:
    """
    Convert attention rollout into a 2D spatial heatmap.

    Args:
        rollout: Rollout tensor (B, tokens, tokens).
        image_shape: Target heatmap resolution (H, W).

    Returns:
        Heatmap as (H, W) float array in [0, 1].
    """
    rollout_map = rollout[0, 0, 1:]  # CLS token attention to patches
    grid_size = int(np.sqrt(rollout_map.shape[0]))
    cam = rollout_map.reshape(grid_size, grid_size).detach().cpu().numpy()
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-6)
    return cv2.resize(cam, image_shape)


def visualize_gradcam(
    model: nn.Module,
    gradcam: ViTGradCAM,
    dataset,
    index: int,
    device: torch.device,
    id2label: dict,
    figsize: tuple = (10, 4),
) -> None:
    """
    Visualize Grad-CAM for a single sample with original and overlay side by side.

    Args:
        model: The ViT model.
        gradcam: ViTGradCAM instance.
        dataset: Image dataset.
        index: Sample index.
        device: Target device.
        id2label: Label mapping {0: 'real', 1: 'fake'}.
        figsize: Figure size.
    """
    orig, overlay, pred, true_label = run_gradcam(
        model, gradcam, dataset, index, device, id2label,
    )

    plt.figure(figsize=figsize)

    plt.subplot(1, 2, 1)
    plt.imshow(orig)
    plt.title(f"Original (True: {id2label[true_label]})")
    plt.axis("off")

    plt.subplot(1, 2, 2)
    plt.imshow(overlay)
    plt.title(f"Grad-CAM (Pred: {id2label[pred]})")
    plt.axis("off")

    plt.tight_layout()
    plt.show()


def visualize_attention_rollout(
    model: nn.Module,
    dataset,
    index: int,
    device: torch.device,
    id2label: dict,
    figsize: tuple = (15, 4),
) -> None:
    """
    Visualize attention rollout for a single sample.

    Shows original image, raw attention map, and overlay side by side.

    Args:
        model: The ViT model.
        dataset: Image dataset.
        index: Sample index.
        device: Target device.
        id2label: Label mapping.
        figsize: Figure size.
    """
    img_tensor, label = dataset[index]
    img_input = img_tensor.unsqueeze(0).to(device)

    rollout = get_attention_rollout(model, img_input)
    heatmap = generate_rollout_heatmap(rollout)

    orig = unnormalize_image(img_tensor)
    heatmap_colored = (cm.jet(heatmap)[:, :, :3] * 255).astype(np.uint8)
    overlay = cv2.addWeighted(orig, 0.6, heatmap_colored, 0.4, 0)

    pred = model(pixel_values=img_input).logits.argmax(dim=1).item()

    plt.figure(figsize=figsize)

    plt.subplot(1, 3, 1)
    plt.imshow(orig)
    plt.title(f"Original (True: {id2label[label]})")
    plt.axis("off")

    plt.subplot(1, 3, 2)
    plt.imshow(heatmap, cmap="jet")
    plt.title("Attention Rollout")
    plt.axis("off")

    plt.subplot(1, 3, 3)
    plt.imshow(overlay)
    plt.title(f"Overlay (Pred: {id2label[pred]})")
    plt.axis("off")

    plt.tight_layout()
    plt.show()


def compare_real_vs_fake(
    model: nn.Module,
    dataset,
    real_idx: int,
    fake_idx: int,
    device: torch.device,
    id2label: dict,
    figsize: tuple = (14, 6),
) -> None:
    """
    Compare attention rollout patterns between a real and a fake sample.

    Args:
        model: The ViT model.
        dataset: Image dataset.
        real_idx: Index of a real sample.
        fake_idx: Index of a fake sample.
        device: Target device.
        id2label: Label mapping.
        figsize: Figure size.
    """
    indices = [("REAL", real_idx), ("FAKE", fake_idx)]

    plt.figure(figsize=figsize)

    for i, (label_name, idx) in enumerate(indices):
        img_tensor, label = dataset[idx]
        img_input = img_tensor.unsqueeze(0).to(device)

        rollout = get_attention_rollout(model, img_input)
        heatmap = generate_rollout_heatmap(rollout)

        orig = unnormalize_image(img_tensor)
        heatmap_colored = (cm.jet(heatmap)[:, :, :3] * 255).astype(np.uint8)
        overlay = cv2.addWeighted(orig, 0.6, heatmap_colored, 0.4, 0)

        pred = model(pixel_values=img_input).logits.argmax(dim=1).item()

        plt.subplot(1, 2, i + 1)
        plt.imshow(overlay)
        plt.title(f"{label_name}\nPredicted: {id2label[pred]}")
        plt.axis("off")

    plt.tight_layout()
    plt.show()
