"""
Training and evaluation functions for the deepfake detection pipeline.

Includes mixed-precision training with gradient accumulation,
evaluation with detailed metrics, and early stopping logic.
"""

import torch
import torch.nn as nn
import numpy as np
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from tqdm import tqdm


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    scaler: torch.amp.GradScaler,
    accumulation_steps: int = 1,
) -> tuple[float, float]:
    """
    Train for one epoch with mixed precision and gradient accumulation.

    Args:
        model: The ViT model.
        loader: Training DataLoader.
        optimizer: Optimizer instance.
        criterion: Loss function.
        device: Target device.
        scaler: AMP GradScaler for mixed precision.
        accumulation_steps: Number of steps for gradient accumulation.

    Returns:
        Tuple of (epoch_loss, epoch_accuracy).
    """
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    pbar = tqdm(loader, desc="Training", leave=False)

    for i, (images, labels) in enumerate(pbar):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        with torch.amp.autocast(device_type="cuda"):
            outputs = model(pixel_values=images)
            logits = outputs.logits if hasattr(outputs, "logits") else outputs
            loss = criterion(logits, labels)

            if accumulation_steps > 1:
                loss = loss / accumulation_steps

        scaler.scale(loss).backward()

        if (i + 1) % accumulation_steps == 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()

        running_loss += loss.item() * images.size(0) * accumulation_steps
        preds = torch.argmax(logits, dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

        pbar.set_postfix({"loss": f"{loss.item():.4f}", "acc": f"{correct / total:.4f}"})

    return running_loss / total, correct / total


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    """
    Evaluate model accuracy and loss.

    Args:
        model: The ViT model (set to eval mode internally).
        loader: Evaluation DataLoader.
        criterion: Loss function.
        device: Target device.

    Returns:
        Tuple of (epoch_loss, epoch_accuracy).
    """
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    pbar = tqdm(loader, desc="Evaluating", leave=False)

    with torch.amp.autocast(device_type="cuda"):
        for images, labels in pbar:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            outputs = model(pixel_values=images)
            logits = outputs.logits if hasattr(outputs, "logits") else outputs
            loss = criterion(logits, labels)

            running_loss += loss.item() * images.size(0)
            preds = torch.argmax(logits, dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

            pbar.set_postfix({"loss": f"{loss.item():.4f}", "acc": f"{correct / total:.4f}"})

    return running_loss / total, correct / total


@torch.no_grad()
def evaluate_with_predictions(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """
    Evaluate model and return detailed predictions and probabilities.

    Args:
        model: The ViT model.
        loader: Evaluation DataLoader.
        criterion: Loss function.
        device: Target device.

    Returns:
        Tuple of (avg_loss, predictions, true_labels, probabilities).
    """
    model.eval()
    running_loss = 0.0
    all_preds, all_labels, all_probs = [], [], []

    for inputs, labels in tqdm(loader, desc="Evaluating", leave=False):
        inputs = inputs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        outputs = model(pixel_values=inputs)
        logits = outputs.logits if hasattr(outputs, "logits") else outputs
        loss = criterion(logits, labels)

        running_loss += loss.item() * inputs.size(0)

        probs = torch.softmax(logits, dim=1)
        preds = torch.argmax(probs, dim=1)

        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        all_probs.extend(probs.cpu().numpy())

    avg_loss = running_loss / len(loader.dataset)
    return avg_loss, np.array(all_preds), np.array(all_labels), np.array(all_probs)


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    num_epochs: int = 20,
    learning_rate: float = 1e-4,
    weight_decay: float = 1e-4,
    accumulation_steps: int = 1,
    patience: int = 3,
    save_path: str = "best_deepfake_model.pt",
) -> dict:
    """
    Full training loop with early stopping and checkpoint saving.

    Args:
        model: The ViT model to train.
        train_loader: Training DataLoader.
        val_loader: Validation DataLoader.
        device: Target device.
        num_epochs: Maximum number of training epochs.
        learning_rate: Initial learning rate for AdamW.
        weight_decay: Weight decay for AdamW.
        accumulation_steps: Gradient accumulation steps.
        patience: Early stopping patience (epochs without improvement).
        save_path: Path to save the best model checkpoint.

    Returns:
        Training history dictionary.
    """
    criterion = nn.CrossEntropyLoss()
    optimizer = AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=learning_rate,
        weight_decay=weight_decay,
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=num_epochs)
    scaler = torch.amp.GradScaler("cuda")

    best_val_acc = 0.0
    patience_counter = 0

    history = {
        "train_loss": [], "train_acc": [],
        "val_loss": [], "val_acc": [],
        "lr": [],
    }

    print(f"\n{'=' * 50}")
    print("STARTING TRAINING")
    print(f"{'=' * 50}")

    for epoch in range(num_epochs):
        print(f"\nEpoch {epoch + 1}/{num_epochs}")
        print("-" * 50)

        train_loss, train_acc = train_one_epoch(
            model, train_loader, optimizer, criterion, device, scaler, accumulation_steps,
        )
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)

        scheduler.step()
        current_lr = optimizer.param_groups[0]["lr"]

        # Record history
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["lr"].append(current_lr)

        print(f"Train — Loss: {train_loss:.4f}, Acc: {train_acc:.4f}")
        print(f"Val   — Loss: {val_loss:.4f}, Acc: {val_acc:.4f}")
        print(f"LR: {current_lr:.6f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0

            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_acc": val_acc,
                "val_loss": val_loss,
                "history": history,
            }, save_path)
            print(f"✅ New best model saved (Val Acc: {val_acc:.4f})")
        else:
            patience_counter += 1
            print(f"⚠️  No improvement ({patience_counter}/{patience})")
            if patience_counter >= patience:
                print("🛑 Early stopping triggered!")
                break

    print(f"\n✅ Training complete — Best Val Acc: {best_val_acc:.4f}")
    return history
